"""
Attack Planner — LLM-based strategic attack plan generation.

Takes the complete attack surface from recon agents and generates a
prioritized, structured attack plan with specific assignments per agent.

This replaces the "random exploration" model with directed exploitation.
"""
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

from apps.agentic_orchestrator.intelligence_store import (
    AttackPlan,
    AttackPlanItem,
    AttackSurface,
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
                },
                "required": ["endpoint", "vuln_type", "tools", "assigned_agent", "priority"],
            },
        },
        "authentication_plan": {"type": "object"},
    },
    "required": ["priority_targets"],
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


class AttackPlanner:
    """Generates structured attack plans from recon intelligence."""

    def __init__(self, llm_provider):
        self.llm = llm_provider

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
        user_prompt = self._build_planning_prompt(
            intelligence, past_findings, past_false_positives,
            target_classification=target_classification,
            retrospective=retrospective,
        )

        max_attempts = int(os.getenv("CTF_PLANNER_MAX_ATTEMPTS", "3"))
        token_budgets = [1536, 2304, 3456]

        for attempt in range(1, max_attempts + 1):
            max_tokens = token_budgets[min(attempt - 1, len(token_budgets) - 1)]
            try:
                try:
                    result = self.llm.chat_json(
                        system_prompt=PLANNING_SYSTEM_PROMPT,
                        messages=[{"role": "user", "content": user_prompt}],
                        json_schema=ATTACK_PLAN_SCHEMA,
                        temperature=0.3,
                        max_tokens=max_tokens,
                    )
                except TypeError:
                    # Provider does not support max_tokens kwarg.
                    result = self.llm.chat_json(
                        system_prompt=PLANNING_SYSTEM_PROMPT,
                        messages=[{"role": "user", "content": user_prompt}],
                        json_schema=ATTACK_PLAN_SCHEMA,
                        temperature=0.3,
                    )

                plan = self._build_plan_from_result(run_id, result)
                logger.info(
                    "CTF attack plan generated for run %s on attempt %d: %d items",
                    run_id,
                    attempt,
                    plan.total_items,
                )
                return plan
            except Exception as e:
                logger.warning(
                    "CTF planner attempt %d/%d failed for run %s (max_tokens=%d): %s",
                    attempt,
                    max_attempts,
                    run_id,
                    max_tokens,
                    e,
                )

        logger.error("CTF planner exhausted retries for run %s, using deterministic fallback", run_id)
        return self._fallback_plan(run_id, intelligence, target_classification=target_classification)

    @staticmethod
    def _build_plan_from_result(run_id: str, result: Dict[str, Any]) -> AttackPlan:
        if not isinstance(result, dict):
            raise ValueError("Planner returned non-object result")
        targets = result.get("priority_targets")
        if not isinstance(targets, list) or not targets:
            raise ValueError("Planner returned no priority_targets")

        items = []
        for target in targets:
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
        return AttackPlan(
            run_id=run_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            priority_targets=items,
            authentication_plan=result.get("authentication_plan", {}),
            total_items=len(items),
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
