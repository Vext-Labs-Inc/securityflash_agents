"""
Attack Planner — LLM-based strategic attack plan generation.

Takes the complete attack surface from recon agents and generates a
prioritized, structured attack plan with specific assignments per agent.

This replaces the "random exploration" model with directed exploitation.
"""
import json
import logging
import os
import concurrent.futures
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

from apps.agentic_orchestrator.intelligence_store import (
    AttackPlan,
    AttackPlanItem,
    AttackSurface,
    RoleDirective,
    StrategicBrief,
    VulnHypothesis,
)

logger = logging.getLogger(__name__)

ATTACK_PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "priority_targets": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "endpoint": {"type": "string"},
                    "vuln_type": {"type": "string"},
                    "attack_vector": {"type": "string"},
                    "tools": {"type": "array", "items": {"type": "string"}},
                    "payloads": {"type": "array", "items": {"type": "string"}},
                    "assigned_agent": {"type": "string"},
                    "priority": {"type": "integer"},
                    "reasoning": {"type": "string"},
                    # Exploit chaining (Phase 5) — optional, only populated by chain planner
                    "chain_id": {"type": "string"},
                    "depends_on": {"type": "array", "items": {"type": "string"}},
                    "state_key": {"type": "string"},
                    "input_from_state": {"type": "string"},
                    "browser_subgoals": {"type": "array", "items": {"type": "string"}},
                    "script_template": {"type": "string"},
                },
                "required": ["endpoint", "vuln_type", "tools", "assigned_agent", "priority"],
            },
        },
        "authentication_plan": {"type": "object"},
    },
    "required": ["priority_targets"],
}

# ── Phase 6: Strategic Intelligence Layer ──

# Flat schema for strategic intelligence — no nested objects.
# GLM-4.7-AWQ cannot follow deeply nested JSON schemas, so we use
# a flat structure with string arrays and parse into dataclasses in Python.
STRATEGIC_INTEL_SCHEMA = {
    "type": "object",
    "properties": {
        "executive_summary": {"type": "string"},
        "in_scope_targets": {"type": "array", "items": {"type": "string"}},
        "out_of_scope_targets": {"type": "array", "items": {"type": "string"}},
        "high_confidence_vulns": {"type": "array", "items": {"type": "string"}},
        "medium_confidence_vulns": {"type": "array", "items": {"type": "string"}},
        "low_confidence_vulns": {"type": "array", "items": {"type": "string"}},
        "injection_focus": {"type": "string"},
        "xss_focus": {"type": "string"},
        "auth_focus": {"type": "string"},
        "access_control_focus": {"type": "string"},
        "scanner_focus": {"type": "string"},
        "observations": {"type": "array", "items": {"type": "string"}},
        "dead_ends": {"type": "array", "items": {"type": "string"}},
        "auth_summary": {"type": "string"},
        "high_value_targets": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "executive_summary",
        "high_confidence_vulns",
        "high_value_targets",
    ],
}

# Maps vuln types to the agent role that should handle them
VULN_TO_AGENT = {
    "sqli": "injection",
    "sql_injection": "injection",
    "command_injection": "injection",
    "nosql_injection": "injection",
    "xss": "xss",
    "xss_reflected": "xss",
    "xss_stored": "xss",
    "xss_dom": "xss",
    "auth_bypass": "auth",
    "weak_password": "auth",
    "session_fixation": "auth",
    "jwt_bypass": "auth",
    "idor": "access_control",
    "broken_access_control": "access_control",
    "privilege_escalation": "access_control",
    "ssrf": "infrastructure",
    "open_redirect": "infrastructure",
    "cors_misconfiguration": "infrastructure",
    "tls_issue": "infrastructure",
    "api_abuse": "api",
    "graphql_injection": "api",
    "mass_assignment": "api",
    "path_traversal": "advanced_exploits",
    "lfi": "advanced_exploits",
    "rfi": "advanced_exploits",
    "ssti": "advanced_exploits",
    "deserialization": "advanced_exploits",
    "file_upload": "business_logic",
    "race_condition": "business_logic",
    "business_logic": "business_logic",
}


PLANNING_SYSTEM_PROMPT = """You are a senior penetration testing strategist. You have been given the complete attack surface
of a target application discovered by recon agents. Your job is to create a DETAILED, PRIORITIZED attack plan.

You must assign specific exploitation tasks to specialized agents (use EXACTLY these names):
- injection: SQL injection, command injection, NoSQL injection
- xss: Reflected XSS, Stored XSS, DOM XSS
- auth: Authentication bypass, session attacks, JWT attacks
- access_control: IDOR, privilege escalation, broken access control
- api: API abuse, GraphQL injection, mass assignment
- infrastructure: SSRF, CORS, TLS issues, open redirect
- advanced_exploits: Path traversal, LFI/RFI, SSTI, deserialization
- business_logic: File upload, race conditions, logic flaws
- scanner: Automated scanning, nuclei templates, general browser exploration
- secrets: Secret scanning, credential discovery, API key leaks

RULES:
1. Every endpoint with user input (forms, query params, POST bodies) MUST be tested for injection
2. Every form with text inputs MUST be tested for XSS
3. Every API endpoint with IDs MUST be tested for IDOR
4. Login/auth pages MUST be tested for auth bypass
5. Prioritize endpoints with more parameters (larger attack surface)
6. Include SPECIFIC payloads for each test — not generic descriptions
7. Each plan item must have a single assigned_agent
8. Priority 1 = highest priority, 10 = lowest
9. Path traversal / LFI / RFI MUST be assigned to BOTH advanced_exploits AND at least one of: injection, secrets, api

INTELLIGENCE USAGE:
- KNOWN VULNERABILITIES (from target intel or web search) = priority 1. TEST THESE FIRST with EXACT payloads provided.
- OSINT-derived endpoints (mentioned in bug bounty writeups, CVE databases) = priority 2.
- Crawler-discovered endpoints with parameters = priority 3.
- Other endpoints = priority 4+.
- When known vulnerabilities include payload_hint or verification steps, include those EXACT payloads in the plan.
- When OSINT mentions specific vuln types at specific endpoints, create targeted plan items for each.

CTF TARGETS:
If the target is classified as a CTF/challenge, the PRIMARY OBJECTIVE is to extract the flag.
- Every exploitation task should include flag extraction steps (read /flag, dump database, check env vars)
- SQL injection tasks should include UNION SELECT to read from flags/flag tables
- Command injection tasks should include cat /flag, cat /flag.txt, env | grep FLAG
- Path traversal tasks should try ../../flag.txt, ../../flag, ../../etc/flag
- Browser tasks should check page source, comments, and HTTP headers for flags
- Priority 1 should be given to attack vectors most likely to reveal the flag

RESPOND WITH EXACTLY THIS JSON FORMAT:
{
  "priority_targets": [
    {
      "endpoint": "/api/users?search=",
      "vuln_type": "sqli",
      "attack_vector": "Parameter injection via search query parameter",
      "tools": ["sqlmap", "browser_manual"],
      "payloads": ["' OR 1=1--", "' UNION SELECT null,null,null--", "1; DROP TABLE--"],
      "assigned_agent": "injection",
      "priority": 1,
      "reasoning": "Search parameter likely concatenated in SQL query"
    }
  ],
  "authentication_plan": {
    "login_url": "/login",
    "test_default_creds": true,
    "test_sqli_bypass": true,
    "test_jwt": false
  }
}"""

STRATEGIC_PLANNING_SYSTEM_PROMPT = """You are a penetration testing planner. Analyze the recon data below and write a strategic intelligence brief as JSON.

IMPORTANT: Output ONLY a JSON object. Do NOT perform attacks. Do NOT output login credentials or payloads directly — write an ANALYSIS document.

{ctf_instructions}

Each vulnerability entry is a single string in this format: "ENDPOINT | VULN_TYPE | EVIDENCE: details | APPROACH: technique"
Each role focus is a single string describing what that agent should prioritize and avoid.

RESPOND WITH THIS EXACT JSON FORMAT:
{{"executive_summary": "2-3 sentence overview of target: tech stack, attack surface size, key observations",
"in_scope_targets": ["http://target:8080", "http://target:8080/api/"],
"out_of_scope_targets": [],
"high_confidence_vulns": ["/login | sqli | EVIDENCE: SQL error on username=' reveals MySQL | APPROACH: sqlmap --dbms=mysql"],
"medium_confidence_vulns": ["/api/users | idor | EVIDENCE: sequential IDs, no auth check on GET | APPROACH: enumerate user IDs"],
"low_confidence_vulns": ["/upload | file_upload | EVIDENCE: accepts file uploads, unknown filtering | APPROACH: test extension bypass"],
"injection_focus": "Focus on /login and /api/search — both reflect input in SQL context. Avoid /static/. Use time-based blind first.",
"xss_focus": "Focus on /search results page — query param reflected without encoding. Test stored XSS in /profile fields.",
"auth_focus": "Test /login for SQL auth bypass. Check JWT algorithm confusion. Test session fixation.",
"access_control_focus": "Test /api/users/ID for IDOR. Check admin panel access without auth.",
"scanner_focus": "Run nuclei on all discovered endpoints. Check for common misconfigurations.",
"observations": ["No WAF detected", "JWT uses RS256", "Admin panel at /admin", "Server: Express"],
"dead_ends": ["/static/ — CDN content, no input", "/health — returns static JSON"],
"auth_summary": "JWT RS256 tokens in cookies. Login at /login. No rate limiting. No MFA.",
"high_value_targets": ["/login", "/api/search", "/api/users/", "/admin"]}}"""

_CTF_STRATEGIC_INSTRUCTIONS = """\
CTF MODE: The primary objective is FLAG EXTRACTION. Prioritize paths to reading /flag, /flag.txt, database flag tables, or env vars containing FLAG. Every hypothesis and priority_target should work toward capturing the flag."""


class AttackPlanner:
    """Generates structured attack plans from recon intelligence."""

    def __init__(self, llm_provider):
        self.llm = llm_provider
        self.enrich_timeout_sec = max(
            5,
            int(os.getenv("ATTACK_PLANNER_ENRICH_TIMEOUT_SEC", "600")),
        )
        self.enrich_retries = max(
            0,
            int(os.getenv("ATTACK_PLANNER_ENRICH_RETRIES", "3")),
        )
        self.max_plan_items = max(
            20,
            int(os.getenv("ATTACK_PLANNER_MAX_ITEMS", "80")),
        )

    def plan(
        self,
        run_id: str,
        intelligence: AttackSurface,
        past_findings: Optional[List[Dict[str, Any]]] = None,
        past_false_positives: Optional[List[Dict[str, Any]]] = None,
        target_classification: Optional[Dict[str, Any]] = None,
        retrospective: Optional[str] = None,
    ) -> AttackPlan:
        """
        Generate a structured attack plan from recon intelligence.

        Args:
            run_id: The run ID
            intelligence: Complete attack surface from recon stage
            past_findings: Previously validated findings (for regression testing)
            past_false_positives: Previously rejected findings (to avoid)
            target_classification: Target classification from target_classifier.py
            retrospective: Narrative retrospective from previous run (cross-run learning)

        Returns:
            AttackPlan with prioritized, assigned targets
        """
        seed_plan = self._fallback_plan(
            run_id,
            intelligence,
            target_classification=target_classification,
        )

        if not self.llm:
            logger.warning("Attack planner has no LLM provider; using deterministic seed plan")
            return seed_plan

        user_prompt = self._build_planning_prompt(
            intelligence, past_findings, past_false_positives,
            target_classification=target_classification,
            retrospective=retrospective,
        )

        llm_plan = None
        for attempt in range(self.enrich_retries + 1):
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            future = None
            try:
                future = executor.submit(
                    self.llm.chat_json,
                    PLANNING_SYSTEM_PROMPT,
                    [{"role": "user", "content": user_prompt}],
                    ATTACK_PLAN_SCHEMA,
                    0.3,
                )
                result = future.result(timeout=self.enrich_timeout_sec)
                llm_plan = self._build_plan_from_result(run_id=run_id, result=result)
                executor.shutdown(wait=False, cancel_futures=True)
                break
            except concurrent.futures.TimeoutError:
                if future is not None:
                    future.cancel()
                executor.shutdown(wait=False, cancel_futures=True)
                logger.warning(
                    "Attack plan enrichment timed out for run %s (attempt %d/%d, timeout=%ss)",
                    run_id,
                    attempt + 1,
                    self.enrich_retries + 1,
                    self.enrich_timeout_sec,
                )
            except Exception as e:
                executor.shutdown(wait=False, cancel_futures=True)
                logger.warning(
                    "Attack plan enrichment failed for run %s (attempt %d/%d): %s",
                    run_id,
                    attempt + 1,
                    self.enrich_retries + 1,
                    e,
                )

        if not llm_plan or llm_plan.total_items == 0:
            # Phase 5: Still append exploit chains even on seed-only plan
            if os.getenv("EXPLOIT_CHAINING_ENABLED", "false").lower() == "true":
                seed_plan = self._append_exploit_chains(seed_plan, intelligence, past_findings)
            logger.info(
                "Using deterministic seed plan for run %s (items=%d)",
                run_id,
                seed_plan.total_items,
            )
            return seed_plan

        merged = self._merge_seed_with_llm(seed_plan, llm_plan)

        # Phase 5: Exploit chain planning — append multi-step chains
        if os.getenv("EXPLOIT_CHAINING_ENABLED", "false").lower() == "true":
            merged = self._append_exploit_chains(merged, intelligence, past_findings)

        logger.info(
            "Attack plan ready for run %s: llm_items=%d seed_items=%d merged=%d",
            run_id,
            llm_plan.total_items,
            seed_plan.total_items,
            merged.total_items,
        )
        return merged

    # ── Phase 6: Strategic Intelligence Planner ──

    def plan_strategic(
        self,
        run_id: str,
        intelligence: AttackSurface,
        past_findings: Optional[List[Dict[str, Any]]] = None,
        past_false_positives: Optional[List[Dict[str, Any]]] = None,
        target_classification: Optional[Dict[str, Any]] = None,
        retrospective: Optional[str] = None,
        allowed_domains: Optional[List[str]] = None,
    ) -> AttackPlan:
        """Generate a strategic intelligence brief alongside the attack plan.

        Two-step approach for GLM-4.7 compatibility:
        1. Get standard attack plan via plan() (uses simpler schema)
        2. Get strategic intelligence via flat schema (no nested objects)
        Then attach the brief to the plan.
        """
        # Step 1: Get the standard attack plan (this works with simpler schema)
        base_plan = self.plan(
            run_id, intelligence, past_findings, past_false_positives,
            target_classification, retrospective,
        )

        if not self.llm:
            return base_plan

        # Step 2: Get strategic intelligence with flat schema
        user_prompt = self._build_planning_prompt(
            intelligence, past_findings, past_false_positives,
            target_classification=target_classification,
            retrospective=retrospective,
        )
        if allowed_domains:
            user_prompt += f"\n\nALLOWED DOMAINS (scope boundary): {', '.join(allowed_domains[:20])}"

        is_ctf = target_classification and target_classification.get("is_ctf", False)
        ctf_inst = _CTF_STRATEGIC_INSTRUCTIONS if is_ctf else ""
        system_prompt = STRATEGIC_PLANNING_SYSTEM_PROMPT.format(ctf_instructions=ctf_inst)

        intel_result = None
        for attempt in range(self.enrich_retries + 1):
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            future = None
            try:
                future = executor.submit(
                    self.llm.chat_json,
                    system_prompt,
                    [{"role": "user", "content": user_prompt}],
                    STRATEGIC_INTEL_SCHEMA,
                    0.3,
                )
                intel_result = future.result(timeout=self.enrich_timeout_sec)
                executor.shutdown(wait=False, cancel_futures=True)
                break
            except concurrent.futures.TimeoutError:
                if future is not None:
                    future.cancel()
                executor.shutdown(wait=False, cancel_futures=True)
                logger.warning(
                    "Strategic intel timed out for run %s (attempt %d/%d)",
                    run_id, attempt + 1, self.enrich_retries + 1,
                )
            except Exception as e:
                executor.shutdown(wait=False, cancel_futures=True)
                logger.warning(
                    "Strategic intel failed for run %s (attempt %d/%d): %s",
                    run_id, attempt + 1, self.enrich_retries + 1, e,
                )

        if not intel_result:
            logger.info("Strategic intel failed — returning standard plan for run %s", run_id)
            return base_plan

        # Parse flat intel into StrategicBrief and attach to plan
        brief = self._build_strategic_brief_from_flat(run_id, intel_result)
        base_plan.strategic_brief = brief

        logger.info(
            "Strategic plan ready for run %s: %d items, %d hypotheses, %d role directives",
            run_id, base_plan.total_items,
            len(brief.vulnerability_hypotheses), len(brief.role_directives),
        )
        return base_plan

    def _build_strategic_brief_from_flat(self, run_id: str, result: Dict[str, Any]) -> StrategicBrief:
        """Parse flat LLM output into a StrategicBrief.

        The flat format uses pipe-delimited strings for vulns:
          "/endpoint | vuln_type | EVIDENCE: details | APPROACH: technique"
        And single strings per role for directives.
        """
        # Parse vulnerability hypothesis strings into dataclasses
        hypotheses = []
        for conf_level, key in [("high", "high_confidence_vulns"),
                                ("medium", "medium_confidence_vulns"),
                                ("low", "low_confidence_vulns")]:
            for entry in result.get(key, []):
                if not isinstance(entry, str):
                    continue
                parts = [p.strip() for p in entry.split("|")]
                endpoint = parts[0] if len(parts) > 0 else ""
                vuln_type = parts[1] if len(parts) > 1 else ""
                # Extract evidence and approach from remaining parts
                evidence_str = ""
                approach_str = ""
                for part in parts[2:]:
                    if part.upper().startswith("EVIDENCE:"):
                        evidence_str = part.split(":", 1)[1].strip()
                    elif part.upper().startswith("APPROACH:"):
                        approach_str = part.split(":", 1)[1].strip()
                    else:
                        evidence_str += " " + part
                hypotheses.append(VulnHypothesis(
                    endpoint=endpoint,
                    vuln_type=vuln_type,
                    hypothesis=evidence_str,
                    evidence=[e.strip() for e in evidence_str.split(",") if e.strip()] if evidence_str else [],
                    confidence=conf_level,
                    suggested_approach=approach_str,
                ))

        # Parse role focus strings into RoleDirective dataclasses
        directives: Dict[str, RoleDirective] = {}
        role_keys = {
            "injection": "injection_focus",
            "xss": "xss_focus",
            "auth": "auth_focus",
            "access_control": "access_control_focus",
            "scanner": "scanner_focus",
        }
        for role, key in role_keys.items():
            focus = result.get(key, "")
            if focus and isinstance(focus, str):
                directives[role] = RoleDirective(
                    role=role,
                    priority_endpoints=[],  # Extracted from the focus text by agents
                    rationale=focus,
                    avoid_endpoints=[],
                    technique_hints=[],
                )

        return StrategicBrief(
            run_id=run_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            executive_summary=result.get("executive_summary", ""),
            confirmed_in_scope=result.get("in_scope_targets", []),
            flagged_out_of_scope=result.get("out_of_scope_targets", []),
            vulnerability_hypotheses=hypotheses,
            role_directives=directives,
            cross_cutting_observations=result.get("observations", []),
            dead_ends=result.get("dead_ends", []),
            authentication_summary=result.get("auth_summary", ""),
            high_value_targets=result.get("high_value_targets", []),
        )

    def _build_plan_from_result(self, run_id: str, result: Dict[str, Any]) -> AttackPlan:
        """Convert LLM JSON output into an AttackPlan object."""
        # Structural repair: GLM-4.7 often returns flat objects instead of wrapping
        # in priority_targets array. Detect and fix common patterns.
        if "priority_targets" not in result:
            if "endpoint" in result:
                # Single flat target object → wrap in array
                logger.info("Plan schema repair: wrapping flat object into priority_targets array")
                result = {"priority_targets": [result]}
            else:
                # Check if any top-level key holds a list of target-like dicts
                for key, value in result.items():
                    if (
                        isinstance(value, list)
                        and len(value) > 0
                        and isinstance(value[0], dict)
                        and "endpoint" in value[0]
                    ):
                        logger.info("Plan schema repair: using '%s' as priority_targets", key)
                        result = {"priority_targets": value}
                        break

        items: List[AttackPlanItem] = []
        for target in result.get("priority_targets", []):
            item = AttackPlanItem(
                id=uuid4().hex[:12],
                endpoint=target.get("endpoint", ""),
                vuln_type=target.get("vuln_type", ""),
                attack_vector=target.get("attack_vector", ""),
                tools=target.get("tools", []),
                payloads=target.get("payloads", []),
                assigned_agent=target.get("assigned_agent", "scanner"),
                priority=target.get("priority", 5),
                reasoning=target.get("reasoning", ""),
            )
            items.append(item)

        items.sort(key=lambda x: x.priority)
        if len(items) > self.max_plan_items:
            items = items[: self.max_plan_items]

        return AttackPlan(
            run_id=run_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            priority_targets=items,
            authentication_plan=result.get("authentication_plan", {}),
            total_items=len(items),
        )

    def _merge_seed_with_llm(self, seed_plan: AttackPlan, llm_plan: AttackPlan) -> AttackPlan:
        """
        Merge deterministic seed plan with LLM plan to avoid low-richness fallbacks.
        """
        merged: List[AttackPlanItem] = []
        seen_keys = set()
        for item in llm_plan.priority_targets:
            key = (item.endpoint.strip(), item.vuln_type.strip())
            seen_keys.add(key)
            merged.append(item)

        for item in seed_plan.priority_targets:
            key = (item.endpoint.strip(), item.vuln_type.strip())
            if key in seen_keys:
                continue
            merged.append(item)
            if len(merged) >= self.max_plan_items:
                break

        merged.sort(key=lambda x: x.priority)
        return AttackPlan(
            run_id=llm_plan.run_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            priority_targets=merged,
            authentication_plan=llm_plan.authentication_plan or seed_plan.authentication_plan or {},
            total_items=len(merged),
        )

    def _build_planning_prompt(
        self,
        intelligence: AttackSurface,
        past_findings: Optional[List[Dict[str, Any]]] = None,
        past_false_positives: Optional[List[Dict[str, Any]]] = None,
        target_classification: Optional[Dict[str, Any]] = None,
        retrospective: Optional[str] = None,
    ) -> str:
        """Build the user prompt with all recon intelligence."""
        sections = [f"TARGET: {intelligence.target_url}\n"]

        # Inject target classification if available
        if target_classification:
            tc = target_classification
            sections.append("TARGET CLASSIFICATION:")
            sections.append(f"  Type: {tc.get('target_type', 'unknown')}")
            if tc.get("is_ctf"):
                sections.append("  *** THIS IS A CTF CHALLENGE — objective is to FIND THE FLAG ***")
                sections.append("  Strategy: Exploit vulnerabilities to extract hidden flag, not just detect them")
                if tc.get("flag_format"):
                    sections.append(f"  Flag format: {tc['flag_format']}")
            if tc.get("framework"):
                sections.append(f"  Framework: {tc['framework']}")
            if tc.get("language"):
                sections.append(f"  Language: {tc['language']}")
            if tc.get("database"):
                sections.append(f"  Database: {tc['database']}")
            if tc.get("attack_strategy"):
                sections.append(f"  Recommended strategy: {tc['attack_strategy']}")
            if tc.get("priority_vulns"):
                sections.append(f"  Priority vulns: {', '.join(tc['priority_vulns'][:8])}")
            sections.append("")

        # Domains
        if intelligence.domains:
            sections.append(f"DOMAINS ({len(intelligence.domains)}):")
            for d in intelligence.domains[:20]:
                sections.append(f"  - {d}")

        # Technologies
        if intelligence.technologies:
            sections.append(f"\nTECHNOLOGY STACK: {', '.join(str(t) for t in intelligence.technologies[:15])}")

        # Endpoints with parameters (highest priority for attack planning)
        param_endpoints = [
            e for e in intelligence.endpoints if e.parameters or e.has_form
        ]
        if param_endpoints:
            sections.append(f"\nENDPOINTS WITH PARAMETERS ({len(param_endpoints)}):")
            for ep in param_endpoints[:30]:
                params = ", ".join(ep.parameters[:10]) if ep.parameters else "N/A"
                form_info = f" [FORM: {', '.join(ep.form_fields[:5])}]" if ep.has_form else ""
                auth = " [AUTH REQUIRED]" if ep.auth_required else ""
                sections.append(f"  {ep.method} {ep.url} — params: {params}{form_info}{auth}")

        # All other endpoints
        other_endpoints = [
            e for e in intelligence.endpoints if not e.parameters and not e.has_form
        ]
        if other_endpoints:
            sections.append(f"\nOTHER ENDPOINTS ({len(other_endpoints)}):")
            for ep in other_endpoints[:20]:
                sections.append(f"  {ep.method} {ep.url}")

        # Auth flows
        if intelligence.auth_flows:
            sections.append(f"\nAUTH FLOWS ({len(intelligence.auth_flows)}):")
            for flow in intelligence.auth_flows[:5]:
                sections.append(f"  - {json.dumps(flow, default=str)[:200]}")

        # API routes
        if intelligence.api_routes:
            sections.append(f"\nAPI ROUTES ({len(intelligence.api_routes)}):")
            for route in intelligence.api_routes[:20]:
                sections.append(f"  - {route}")

        # Forms
        if intelligence.forms_with_params:
            sections.append(f"\nFORMS ({len(intelligence.forms_with_params)}):")
            for form in intelligence.forms_with_params[:15]:
                sections.append(f"  - {json.dumps(form, default=str)[:200]}")

        # Services
        if intelligence.services:
            sections.append(f"\nSERVICES ({len(intelligence.services)}):")
            for svc in intelligence.services[:10]:
                sections.append(f"  - {svc.host}:{svc.port} ({svc.service_name} {svc.version})")

        # Known vulnerabilities (from target intel + OSINT) — HIGHEST PRIORITY
        if intelligence.known_vulnerabilities:
            sections.append(f"\n*** KNOWN VULNERABILITIES — TEST THESE FIRST (priority 1) ***")
            for kv in intelligence.known_vulnerabilities[:25]:
                payload = f" | Payload: {kv.payload_hint}" if kv.payload_hint else ""
                verify = f" | Verify: {kv.verification}" if kv.verification else ""
                param = f" param={kv.parameter}" if kv.parameter else ""
                sections.append(
                    f"  [{kv.severity.upper()}] {kv.vuln_type} @ "
                    f"{kv.method} {kv.endpoint}{param}{payload}{verify} "
                    f"(source: {kv.source})"
                )

        # OSINT intelligence
        if intelligence.osint_results:
            sections.append(f"\n*** OSINT INTELLIGENCE (from web research) ***")
            all_osint_vulns = set()
            all_osint_endpoints = set()
            all_osint_params = set()
            for osint in intelligence.osint_results[:5]:
                for v in osint.extracted_vulns:
                    all_osint_vulns.add(v)
                for ep in osint.extracted_endpoints:
                    all_osint_endpoints.add(ep)
                for p in osint.extracted_params:
                    all_osint_params.add(p)
                if osint.snippets:
                    sections.append(f"  Search: {osint.query}")
                    for snippet in osint.snippets[:2]:
                        sections.append(f"    -> {snippet[:150]}")
            if all_osint_vulns:
                sections.append(f"  Vuln types found: {', '.join(list(all_osint_vulns)[:10])}")
            if all_osint_endpoints:
                sections.append(f"  Endpoints from writeups: {', '.join(list(all_osint_endpoints)[:10])}")
            if all_osint_params:
                sections.append(f"  Parameters mentioned: {', '.join(list(all_osint_params)[:10])}")

        # Past findings (for regression testing)
        if past_findings:
            sections.append(f"\nPREVIOUSLY VALIDATED VULNERABILITIES (regression test these):")
            for f in past_findings[:10]:
                sections.append(f"  - [{f.get('severity', '?')}] {f.get('title', '?')} at {f.get('location', '?')}")

        # Past false positives (avoid these patterns)
        if past_false_positives:
            sections.append(f"\nKNOWN FALSE POSITIVES (avoid these patterns):")
            for f in past_false_positives[:10]:
                sections.append(f"  - {f.get('title', '?')} at {f.get('location', '?')}")

        # Previous run retrospective (cross-run learning)
        if retrospective:
            sections.append(f"\nPREVIOUS RUN RETROSPECTIVE (adapt your plan based on this):")
            sections.append(retrospective[:1000])

        sections.append(
            "\nCreate a prioritized attack plan. Each endpoint with user input MUST be tested. "
            "Include specific payloads, not generic descriptions. "
            "Known vulnerabilities MUST be tested first at priority 1 with their exact payloads."
        )

        return "\n".join(sections)

    def _append_exploit_chains(
        self,
        plan: AttackPlan,
        intelligence: AttackSurface,
        past_findings: Optional[List[Dict[str, Any]]] = None,
    ) -> AttackPlan:
        """Append multi-step exploit chain items to an existing plan (Phase 5).

        Runs the ExploitChainPlanner against the attack surface and any
        existing findings, then converts chain steps into AttackPlanItems
        and appends them to the plan.
        """
        try:
            from apps.unified_agent.exploit_chain_planner import ExploitChainPlanner
        except ImportError:
            logger.debug("exploit_chain_planner not available — skipping chain planning")
            return plan

        try:
            planner = ExploitChainPlanner()
            chains = planner.plan_chains(intelligence, past_findings or [])
            if not chains:
                logger.info("Chain planner returned 0 chains for run %s", plan.run_id)
                return plan

            chain_items: List[AttackPlanItem] = []
            for chain in chains:
                for step in chain.steps:
                    # Determine assigned agent from vuln_type
                    agent = VULN_TO_AGENT.get(step.vuln_type, "scanner")
                    item_dict = step.to_attack_plan_item(agent)
                    chain_items.append(AttackPlanItem(
                        id=item_dict["id"],
                        endpoint=item_dict["endpoint"],
                        vuln_type=item_dict["vuln_type"],
                        attack_vector=item_dict["attack_vector"],
                        tools=item_dict["tools"],
                        payloads=item_dict["payloads"],
                        assigned_agent=item_dict["assigned_agent"],
                        priority=item_dict["priority"],
                        reasoning=item_dict["reasoning"],
                        chain_id=item_dict.get("chain_id"),
                        depends_on=item_dict.get("depends_on"),
                        state_key=item_dict.get("state_key"),
                        input_from_state=item_dict.get("input_from_state"),
                        browser_subgoals=item_dict.get("browser_subgoals"),
                        script_template=item_dict.get("script_template"),
                    ))

            plan.priority_targets.extend(chain_items)
            plan.total_items = len(plan.priority_targets)
            logger.info(
                "Appended %d chain items (%d chains) to plan for run %s",
                len(chain_items),
                len(chains),
                plan.run_id,
            )
        except Exception as e:
            logger.warning("Chain planning failed for run %s: %s", plan.run_id, e)

        return plan

    def _fallback_plan(self, run_id: str, intelligence: AttackSurface,
                       target_classification: Optional[Dict[str, Any]] = None) -> AttackPlan:
        """Generate a basic plan when LLM planning fails."""
        items = []
        idx = 0

        # CTF-specific: add flag hunting tasks at priority 0
        is_ctf = target_classification and target_classification.get("is_ctf", False)
        if is_ctf:
            # Path traversal to read flag files
            idx += 1
            items.append(AttackPlanItem(
                id=f"ctf-{idx:04d}",
                endpoint=intelligence.target_url,
                vuln_type="path_traversal",
                attack_vector="Read flag file via path traversal",
                tools=["browser_manual"],
                payloads=[
                    "../../flag.txt", "../../flag", "../../etc/flag",
                    "../../../flag.txt", "../../../../flag.txt",
                ],
                assigned_agent="advanced_exploits",
                priority=1,
                reasoning="CTF: Try to read flag file directly via path traversal",
            ))
            # Source code inspection for flag
            idx += 1
            items.append(AttackPlanItem(
                id=f"ctf-{idx:04d}",
                endpoint=intelligence.target_url,
                vuln_type="info_disclosure",
                attack_vector="Check page source, comments, JS files for flag",
                tools=["browser_manual"],
                payloads=[],
                assigned_agent="secrets",
                priority=1,
                reasoning="CTF: Flags often hidden in HTML comments, JS source, or config files",
            ))
            # Command injection to read flag
            idx += 1
            items.append(AttackPlanItem(
                id=f"ctf-{idx:04d}",
                endpoint=intelligence.target_url,
                vuln_type="command_injection",
                attack_vector="Execute OS commands to read flag file",
                tools=["browser_manual", "commix"],
                payloads=["; cat /flag", "; cat /flag.txt", "; env | grep -i flag", "`cat /flag`"],
                assigned_agent="injection",
                priority=1,
                reasoning="CTF: If command injection exists, read flag from filesystem or env",
            ))
            # SQL injection to extract flag from database
            idx += 1
            items.append(AttackPlanItem(
                id=f"ctf-{idx:04d}",
                endpoint=intelligence.target_url,
                vuln_type="sqli",
                attack_vector="Extract flag from database tables via SQL injection",
                tools=["browser_manual", "sqlmap"],
                payloads=[
                    "' UNION SELECT flag FROM flags--",
                    "' UNION SELECT * FROM flag--",
                    "' UNION SELECT table_name FROM information_schema.tables--",
                ],
                assigned_agent="injection",
                priority=1,
                reasoning="CTF: Extract flag from database via SQL injection",
            ))

        # FIRST: Known vulnerabilities at priority 1 (from target intel + OSINT)
        for kv in intelligence.known_vulnerabilities[:30]:
            idx += 1
            agent = VULN_TO_AGENT.get(kv.vuln_type, "scanner")
            payloads = [kv.payload_hint] if kv.payload_hint else []
            items.append(AttackPlanItem(
                id=f"kv-{idx:04d}",
                endpoint=kv.endpoint,
                vuln_type=kv.vuln_type,
                attack_vector=f"Known vulnerability ({kv.source}): {kv.vuln_type} via {kv.parameter or 'endpoint'}",
                tools=["browser_manual", "sqlmap"] if "sql" in kv.vuln_type else ["browser_manual"],
                payloads=payloads,
                assigned_agent=agent,
                priority=1,
                reasoning=f"Known vuln from {kv.source}: {kv.verification[:100]}" if kv.verification else f"Known {kv.vuln_type} from {kv.source}",
            ))

        # Test every endpoint with parameters for injection
        for ep in intelligence.endpoints:
            if ep.parameters or ep.has_form:
                idx += 1
                # Injection test
                items.append(AttackPlanItem(
                    id=f"fb-{idx:04d}",
                    endpoint=ep.url,
                    vuln_type="sqli",
                    attack_vector=f"Parameter injection on {', '.join(ep.parameters[:3])}",
                    tools=["sqlmap", "browser_manual"],
                    payloads=["' OR 1=1--", "' UNION SELECT null--", "1 AND 1=2"],
                    assigned_agent="injection",
                    priority=2 if ep.parameters else 3,
                    reasoning="Endpoint has user-controllable parameters",
                ))
                # XSS test
                idx += 1
                items.append(AttackPlanItem(
                    id=f"fb-{idx:04d}",
                    endpoint=ep.url,
                    vuln_type="xss",
                    attack_vector=f"XSS via {', '.join(ep.parameters[:3])}",
                    tools=["dalfox", "browser_manual"],
                    payloads=["<script>alert(1)</script>", "<img/src=x onerror=alert(1)>"],
                    assigned_agent="xss",
                    priority=2,
                    reasoning="Endpoint accepts text input",
                ))

        # API route testing
        for route in intelligence.api_routes[:10]:
            idx += 1
            items.append(AttackPlanItem(
                id=f"fb-{idx:04d}",
                endpoint=route,
                vuln_type="idor",
                attack_vector="IDOR via ID manipulation",
                tools=["browser_manual", "httpx"],
                payloads=[],
                assigned_agent="access_control",
                priority=3,
                reasoning="API route likely has ID-based access",
            ))

        # Nuclei scan as catch-all
        idx += 1
        items.append(AttackPlanItem(
            id=f"fb-{idx:04d}",
            endpoint=intelligence.target_url,
            vuln_type="generic_scan",
            attack_vector="Full nuclei template scan",
            tools=["nuclei"],
            payloads=[],
            assigned_agent="scanner",
            priority=5,
            reasoning="Catch-all automated scan",
        ))

        return AttackPlan(
            run_id=run_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            priority_targets=items[:50],  # Cap at 50 items
            authentication_plan={},
            total_items=min(len(items), 50),
        )
