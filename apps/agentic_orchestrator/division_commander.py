"""Division Commander — Orchestrator-side LLM coordination for specialist divisions.

Division commanders are NOT separate pods. They are LLM calls made by the
orchestrator during LLM reasoning phases (07, 09, 10) to:
1. Review findings from their division's specialists
2. Propose cross-specialization actions
3. Feed intelligence into the strategist prompt

Example: DC-VULN commander reviews V01_SQLI finding of injectable param at /api/user?id=1
and recommends V06_IDOR test horizontal access on the same endpoint.
"""
import json
import logging
import os
from typing import Any, Dict, List, Optional

from sqlalchemy import text as sa_text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# Division commander system prompts
COMMANDER_PROMPTS: Dict[str, str] = {
    "DC_RECON": """You are the Reconnaissance Division Commander for an autonomous security testing platform.

Your specialists (R01-R16) have completed reconnaissance. Review their findings and:
1. Identify attack surface gaps — what areas haven't been explored?
2. Prioritize targets by potential impact (admin panels, API endpoints, auth flows)
3. Recommend specific follow-up actions for the vulnerability division

Output JSON: {"gaps": [...], "priority_targets": [...], "recommendations": [...]}""",

    "DC_VULN": """You are the Vulnerability Division Commander for an autonomous security testing platform.

Your specialists (V01-V24) have identified potential vulnerabilities. Review their findings and:
1. Identify vulnerability chains — which findings can be combined for higher impact?
2. Prioritize by exploitability (authenticated vs unauthenticated, complexity)
3. Recommend cross-specialization actions (e.g., SQLi finding → assign IDOR test on same endpoint)
4. Flag false positive patterns to avoid

Output JSON: {"chains": [...], "priority_vulns": [...], "cross_actions": [...], "fp_patterns": [...]}""",

    "DC_EXPLOIT": """You are the Exploitation Division Commander for an autonomous security testing platform.

Your specialists (X01-X08) are developing proof-of-concept exploits. Review and:
1. Assess which validated vulnerabilities have highest exploitation potential
2. Recommend exploitation order (quick wins first, then complex chains)
3. Identify evidence requirements for each exploit
4. Flag any scope/authorization concerns

Output JSON: {"exploit_plan": [...], "evidence_needed": [...], "scope_concerns": [...]}""",

    "DC_EVASION": """You are the Evasion Division Commander for an autonomous security testing platform.

Your specialists (E01-E06) handle WAF bypass, rate limiting, and stealth. Review and:
1. Identify which vulnerability tests were blocked by WAF/IDS
2. Recommend specific bypass techniques per blocked test
3. Assess detection risk for planned exploitation actions
4. Suggest timing/throttling adjustments

Output JSON: {"blocked_tests": [...], "bypass_recommendations": [...], "detection_risk": [...]}""",

    "DC_INTEL": """You are the Intelligence Division Commander for an autonomous security testing platform.

Your specialists (T01-T06) gather threat intelligence. Review and:
1. Correlate discovered technologies with known CVEs
2. Identify high-value targets based on tech stack age/version
3. Recommend targeted scanning templates based on tech fingerprints
4. Highlight any critical CVEs with public exploits

Output JSON: {"cve_correlations": [...], "high_value_targets": [...], "template_recommendations": [...]}""",
}

# Divisions that participate in each LLM reasoning phase
PHASE_COMMANDERS: Dict[str, List[str]] = {
    "07_SURFACE_MODELING": ["DC_RECON", "DC_INTEL"],
    "09_CANDIDATE_SYNTHESIS": ["DC_VULN", "DC_EXPLOIT"],
    "10_EXPLOITABILITY_ANALYSIS": ["DC_VULN", "DC_EXPLOIT", "DC_EVASION"],
}


class DivisionCommander:
    """Coordinates specialist divisions via orchestrator-side LLM calls."""

    def __init__(self, llm=None):
        """
        Args:
            llm: LLM provider instance (same one used by strategist).
                 If None, uses Ollama via env vars.
        """
        self.llm = llm

    def run_commanders(
        self,
        db: Session,
        run_id: str,
        phase: str,
    ) -> Dict[str, str]:
        """
        Run division commanders for a given phase.

        Args:
            db: Database session
            run_id: Current run ID
            phase: Phase identifier (e.g., "07_SURFACE_MODELING")

        Returns:
            Dict of division → commander intelligence text
        """
        commander_divisions = PHASE_COMMANDERS.get(phase, [])
        if not commander_divisions:
            return {}

        intelligence: Dict[str, str] = {}

        for division in commander_divisions:
            prompt = COMMANDER_PROMPTS.get(division)
            if not prompt:
                continue

            # Gather division context
            context = self._gather_division_context(db, run_id, division)
            if not context:
                logger.debug("No context for %s commander in run %s, skipping", division, run_id)
                continue

            # Run LLM call
            result = self._call_commander_llm(division, prompt, context)
            if result:
                intelligence[division] = result
                logger.info(
                    "Division commander %s produced %d chars of intelligence for run %s",
                    division, len(result), run_id,
                )

        return intelligence

    def build_strategist_injection(
        self,
        intelligence: Dict[str, str],
    ) -> str:
        """
        Format division intelligence for injection into strategist prompt.

        Returns formatted text block suitable for LLM context.
        """
        if not intelligence:
            return ""

        lines = ["\n## Division Intelligence\n"]
        for division, intel in intelligence.items():
            lines.append(f"### {division} Commander Report")
            lines.append(intel)
            lines.append("")

        return "\n".join(lines)

    def _gather_division_context(
        self,
        db: Session,
        run_id: str,
        division: str,
    ) -> str:
        """Gather relevant context for a division commander."""
        context_parts = []

        if division == "DC_RECON":
            # Gather discovered assets and recon results
            # swarm_tasks_v2 has no stdout column — use input_params for context
            rows = db.execute(
                sa_text("""
                    SELECT command_id, status, CAST(input_params AS TEXT)
                    FROM swarm_tasks_v2
                    WHERE run_id = :run_id
                      AND phase IN ('03_PASSIVE_RECON', '04_ACTIVE_RECON', '05_ENUMERATION')
                      AND status IN ('SUCCESS', 'COMPLETED', 'SUCCEEDED')
                    ORDER BY completed_at DESC NULLS LAST
                    LIMIT 20
                """),
                {"run_id": run_id},
            ).fetchall()

            for row in rows:
                params = (row[2] or "")[:500]
                context_parts.append(f"[{row[0]}] {row[1]}: {params}")

        elif division in ("DC_VULN", "DC_EXPLOIT"):
            # Gather findings
            rows = db.execute(
                sa_text("""
                    SELECT title, severity, category, finding_type, affected_target,
                           validation_status, cve_ids
                    FROM findings
                    WHERE run_id = :run_id
                    ORDER BY
                        CASE CAST(severity AS TEXT)
                            WHEN 'CRITICAL' THEN 1
                            WHEN 'HIGH' THEN 2
                            WHEN 'MEDIUM' THEN 3
                            WHEN 'LOW' THEN 4
                            ELSE 5
                        END
                    LIMIT 30
                """),
                {"run_id": run_id},
            ).fetchall()

            for row in rows:
                cve_info = ""
                if row[6]:
                    cves = row[6] if isinstance(row[6], list) else []
                    if cves:
                        cve_info = f" CVEs: {', '.join(cves[:3])}"
                context_parts.append(
                    f"[{row[1]}] {row[0]} ({row[3]}) at {row[4]} — {row[5]}{cve_info}"
                )

        elif division == "DC_EVASION":
            # Gather blocked/failed tasks
            rows = db.execute(
                sa_text("""
                    SELECT command_id, status, error_message
                    FROM swarm_tasks_v2
                    WHERE run_id = :run_id
                      AND status IN ('BLOCKED', 'ERROR', 'FAILED')
                    ORDER BY completed_at DESC NULLS LAST
                    LIMIT 15
                """),
                {"run_id": run_id},
            ).fetchall()

            for row in rows:
                error = (row[2] or "")[:200]
                context_parts.append(f"[{row[0]}] {row[1]}: {error}")

        elif division == "DC_INTEL":
            # Gather tech fingerprints and CVE data
            rows = db.execute(
                sa_text("""
                    SELECT title, cve_ids, cvss_v3_1_score
                    FROM findings
                    WHERE run_id = :run_id
                      AND cve_ids IS NOT NULL
                      AND cve_ids != '[]'::jsonb
                    LIMIT 20
                """),
                {"run_id": run_id},
            ).fetchall()

            for row in rows:
                cves = row[1] if isinstance(row[1], list) else []
                context_parts.append(
                    f"{row[0]} — CVEs: {', '.join(cves[:5])}, CVSS: {row[2] or '?'}"
                )

        return "\n".join(context_parts) if context_parts else ""

    def _call_commander_llm(
        self,
        division: str,
        system_prompt: str,
        context: str,
    ) -> Optional[str]:
        """Call LLM for division commander reasoning (T2a: DeepSeek V3.2 in-cluster)."""
        if not self.llm:
            try:
                from apps.llm.openai_provider import OpenAIProvider
                deepseek_url = os.getenv(
                    "VLLM_DEEPSEEK_URL",
                    "http://vllm-deepseek-vext-llm.vext-llm.svc.cluster.local:8000",
                )
                deepseek_model = os.getenv("VLLM_DEEPSEEK_MODEL", "deepseek-ai/DeepSeek-V3.2")
                self.llm = OpenAIProvider(
                    api_key="sk-dummy",
                    model=deepseek_model,
                    base_url=deepseek_url,
                    timeout=60.0,
                )
                logger.info("Commander %s using T2a: DeepSeek V3.2 at %s", division, deepseek_url)
            except Exception as exc:
                logger.warning("Cannot create DeepSeek provider for commander %s: %s, trying fallback", division, exc)
                try:
                    from apps.llm.provider_factory import LLMProviderFactory
                    self.llm = LLMProviderFactory.create_provider()
                except Exception:
                    return None

        user_prompt = (
            f"Analyze the following {division} division results and provide your commander assessment.\n\n"
            f"--- Division Results ---\n{context}\n--- End Results ---\n\n"
            "Provide your assessment as structured JSON."
        )

        try:
            response = self.llm.chat(
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                temperature=0.3,
            )
            return response
        except Exception as exc:
            logger.warning("Commander %s LLM call failed: %s", division, exc)
            return None
