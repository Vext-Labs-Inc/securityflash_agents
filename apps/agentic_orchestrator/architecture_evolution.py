"""
Architecture Evolver — Proposes changes to the agent specialization roster
based on historical effectiveness data.

Analyzes which specialties produce validated findings, identifies gaps
in CWE coverage and technology-specific testing, and proposes new
specializations or deprecations.  Proposals are persisted to client_memory
for operator review; nothing is applied automatically.

Feature flag: ARCHITECTURE_EVOLUTION_ENABLED (default false)
"""

from __future__ import annotations

import json
import logging
import os
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import text as sa_text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ARCHITECTURE_EVOLUTION_ENABLED = os.getenv(
    "ARCHITECTURE_EVOLUTION_ENABLED", "false"
).lower() in ("true", "1")

ARCHITECTURE_EVOLUTION_CYCLE_RUNS = int(
    os.getenv("ARCHITECTURE_EVOLUTION_CYCLE_RUNS", "100")
)

_LAST_RUN_KEY = "ARCHITECTURE_EVOLUTION_LAST_RUN"
_PROPOSALS_KEY = "ARCHITECTURE_PROPOSALS"

# Minimum runs a specialty must participate in before being evaluated
_MIN_RUNS_FOR_EVALUATION = 10

# Technology appearance threshold before proposing a specialist
_TECH_FREQUENCY_THRESHOLD = 5

# Known CWE categories for gap analysis
_CWE_CATEGORIES = {
    "injection": ["CWE-89", "CWE-78", "CWE-77", "CWE-94", "CWE-917"],
    "xss": ["CWE-79", "CWE-80"],
    "auth": ["CWE-287", "CWE-306", "CWE-862", "CWE-863"],
    "ssrf": ["CWE-918"],
    "path_traversal": ["CWE-22", "CWE-23"],
    "file_upload": ["CWE-434"],
    "deserialization": ["CWE-502"],
    "crypto": ["CWE-327", "CWE-328", "CWE-330"],
    "info_disclosure": ["CWE-200", "CWE-209", "CWE-532"],
    "business_logic": ["CWE-840", "CWE-841"],
    "race_condition": ["CWE-362", "CWE-367"],
    "api_abuse": ["CWE-285", "CWE-639"],
}


class ArchitectureEvolver:
    """Proposes structural changes to the agent specialization roster.

    Usage in orchestrator finalization::

        evolver = ArchitectureEvolver(db, llm_provider=llm)
        if evolver.should_run():
            effectiveness = evolver.analyze_specialization_effectiveness()
            new_specs = evolver.propose_new_specializations()
            deprecated = evolver.propose_deprecated_specializations()
            new_types = evolver.propose_discovery_types()
    """

    def __init__(self, db: Session, llm_provider):
        self._db = db
        self._llm = llm_provider
        self._enabled = ARCHITECTURE_EVOLUTION_ENABLED

    @property
    def enabled(self) -> bool:
        return self._enabled

    # ------------------------------------------------------------------
    # 1. Specialization effectiveness
    # ------------------------------------------------------------------

    def analyze_specialization_effectiveness(self) -> Dict[str, Dict[str, Any]]:
        """Query findings grouped by the agent specialty that created them.

        Returns:
            {specialty_name: {total_findings, validated_count, fp_count,
             avg_severity, targets_tested}}
        """
        try:
            rows = self._db.execute(sa_text("""
                SELECT
                    et.agent_specialty,
                    COUNT(DISTINCT f.id) AS total_findings,
                    COUNT(DISTINCT f.id) FILTER (
                        WHERE f.validation_status = 'VALIDATED'
                    ) AS validated_count,
                    COUNT(DISTINCT f.id) FILTER (
                        WHERE f.validation_status = 'FALSE_POSITIVE'
                    ) AS fp_count,
                    AVG(CASE CAST(f.severity AS TEXT)
                        WHEN 'critical' THEN 4 WHEN 'high' THEN 3
                        WHEN 'medium' THEN 2 WHEN 'low' THEN 1 ELSE 0
                    END) AS avg_severity,
                    COUNT(DISTINCT et.target_endpoint) AS targets_tested
                FROM execution_telemetry et
                LEFT JOIN findings f ON f.run_id = et.run_id
                    AND f.affected_target = et.target_endpoint
                WHERE et.agent_specialty IS NOT NULL
                GROUP BY et.agent_specialty
                ORDER BY validated_count DESC
            """)).fetchall()

            results: Dict[str, Dict[str, Any]] = {}
            for row in rows:
                specialty = row[0] or "unknown"
                results[specialty] = {
                    "total_findings": int(row[1] or 0),
                    "validated_count": int(row[2] or 0),
                    "fp_count": int(row[3] or 0),
                    "avg_severity": round(float(row[4] or 0), 2),
                    "targets_tested": int(row[5] or 0),
                }

            logger.info(
                "ArchitectureEvolver: analyzed %d specialties", len(results),
            )
            return results

        except Exception as exc:
            logger.warning(
                "ArchitectureEvolver.analyze_specialization_effectiveness error: %s", exc,
            )
            try:
                self._db.rollback()
            except Exception:
                pass
            return {}

    # ------------------------------------------------------------------
    # 2. Propose new specializations
    # ------------------------------------------------------------------

    def propose_new_specializations(self) -> List[Dict[str, Any]]:
        """Identify gaps and propose new agent specializations.

        Analyzes:
        1. Technology frequencies in recent runs (from client_memory
           TECHNOLOGY_STACK). If a technology appears in 5+ runs but
           no existing specialty targets it, propose a specialist.
        2. CWE category coverage gaps: if certain CWE categories have
           low validated finding counts, propose a specialist.

        Returns:
            List of proposal dicts with name, description, rationale, etc.
        """
        proposals: List[Dict[str, Any]] = []

        # --- Technology-based proposals ---
        try:
            proposals.extend(self._propose_from_tech_frequency())
        except Exception as exc:
            logger.debug("Tech frequency proposal failed: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass

        # --- CWE gap-based proposals ---
        try:
            proposals.extend(self._propose_from_cwe_gaps())
        except Exception as exc:
            logger.debug("CWE gap proposal failed: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass

        # --- LLM-assisted proposals ---
        if self._llm and proposals:
            try:
                llm_enhanced = self._enhance_proposals_with_llm(proposals)
                proposals = llm_enhanced
            except Exception as exc:
                logger.debug("LLM proposal enhancement failed: %s", exc)

        # Persist
        self._persist_proposals("new_specializations", proposals)

        return proposals

    def _propose_from_tech_frequency(self) -> List[Dict[str, Any]]:
        """Propose specialists for frequently-seen technologies."""
        row = self._db.execute(sa_text("""
            SELECT memory_value FROM client_memory
            WHERE memory_key = 'TECHNOLOGY_STACK'
            ORDER BY updated_at DESC LIMIT 1
        """)).fetchone()

        if not row or not row[0]:
            return []

        raw = json.loads(row[0]) if isinstance(row[0], str) else row[0]
        if not isinstance(raw, list):
            return []

        # Count technology appearances
        tech_counts: Dict[str, int] = defaultdict(int)
        for entry in raw:
            if isinstance(entry, dict):
                for tech in entry.get("technologies", []):
                    tech_counts[tech.lower()] += 1

        # Get existing specialty names
        existing = set(self.analyze_specialization_effectiveness().keys())
        existing_lower = {s.lower() for s in existing}

        proposals = []
        for tech, count in sorted(tech_counts.items(), key=lambda x: -x[1]):
            if count < _TECH_FREQUENCY_THRESHOLD:
                continue
            if tech in existing_lower:
                continue

            proposals.append({
                "name": f"{tech.upper()}_SPECIALIST",
                "display_name": f"{tech.title()} Security Specialist",
                "division": "ATTACK",
                "description": f"Specialist agent targeting {tech}-specific vulnerabilities",
                "rationale": (
                    f"Technology '{tech}' appeared in {count} recent runs "
                    f"but has no dedicated specialist agent."
                ),
                "subscribes_to": ["RECON_COMPLETE", "ENUM_COMPLETE"],
                "publishes": ["FINDINGS", "TECH_INTEL"],
                "primary_tools": [],
                "source": "tech_frequency",
            })

        return proposals[:5]

    def _propose_from_cwe_gaps(self) -> List[Dict[str, Any]]:
        """Propose specialists for CWE categories with low coverage."""
        rows = self._db.execute(sa_text("""
            SELECT finding_type,
                   COUNT(*) AS total,
                   COUNT(*) FILTER (WHERE validation_status = 'VALIDATED') AS validated
            FROM findings
            WHERE created_at > NOW() - INTERVAL '90 days'
            GROUP BY finding_type
        """)).fetchall()

        covered_types = {}
        for row in rows:
            covered_types[row[0] or ""] = {
                "total": int(row[1] or 0),
                "validated": int(row[2] or 0),
            }

        proposals = []
        for category, cwes in _CWE_CATEGORIES.items():
            # Check if this category has meaningful coverage
            category_validated = sum(
                covered_types.get(cwe, {}).get("validated", 0) for cwe in cwes
            )
            category_total = sum(
                covered_types.get(cwe, {}).get("total", 0) for cwe in cwes
            )

            if category_total == 0 or category_validated < 2:
                proposals.append({
                    "name": f"{category.upper()}_DEEP_SPECIALIST",
                    "display_name": f"{category.replace('_', ' ').title()} Deep Specialist",
                    "division": "ATTACK",
                    "description": (
                        f"Deep specialist for {category} vulnerabilities "
                        f"(CWEs: {', '.join(cwes[:3])})"
                    ),
                    "rationale": (
                        f"CWE category '{category}' has only {category_validated} "
                        f"validated findings across {category_total} total in the "
                        f"last 90 days."
                    ),
                    "subscribes_to": ["RECON_COMPLETE"],
                    "publishes": ["FINDINGS"],
                    "primary_tools": [],
                    "source": "cwe_gap",
                })

        return proposals[:5]

    def _enhance_proposals_with_llm(
        self, proposals: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Use the LLM to add tool recommendations and refine proposals."""
        summary = json.dumps(
            [{"name": p["name"], "rationale": p["rationale"]} for p in proposals],
            indent=2,
        )

        prompt = f"""You are an expert in offensive security tooling and agent architecture.

Given these proposed new agent specializations, suggest 2-3 primary CLI tools
for each one. Also flag any proposals that seem redundant or low-value.

PROPOSALS:
{summary}

Return a JSON array where each item has:
- name: matching the proposal name
- primary_tools: list of 2-3 CLI tool names (e.g. "sqlmap", "nuclei")
- keep: boolean (true to keep, false if redundant)
- note: optional refinement note

Respond with raw JSON only."""

        response = self._llm.chat(
            messages=[
                {"role": "system", "content": "You are a security tooling expert. JSON only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        content = response if isinstance(response, str) else getattr(response, "content", str(response))

        if "<think>" in content:
            import re
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

        content = content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]

        enhancements = json.loads(content)
        if not isinstance(enhancements, list):
            return proposals

        enhancement_map = {e["name"]: e for e in enhancements if isinstance(e, dict)}

        refined = []
        for proposal in proposals:
            enh = enhancement_map.get(proposal["name"], {})
            if enh.get("keep", True) is False:
                logger.debug("LLM flagged '%s' as redundant, dropping", proposal["name"])
                continue
            if enh.get("primary_tools"):
                proposal["primary_tools"] = enh["primary_tools"]
            if enh.get("note"):
                proposal["llm_note"] = enh["note"]
            refined.append(proposal)

        return refined

    # ------------------------------------------------------------------
    # 3. Propose deprecated specializations
    # ------------------------------------------------------------------

    def propose_deprecated_specializations(self) -> List[Dict[str, Any]]:
        """Identify specialties with zero validated findings across 10+ runs.

        Returns:
            List of deprecation proposals with name, reason,
            last_finding_run, and runs_without_findings.
        """
        try:
            rows = self._db.execute(sa_text("""
                WITH specialty_runs AS (
                    SELECT et.agent_specialty,
                           COUNT(DISTINCT et.run_id) AS runs_participated,
                           MAX(CASE WHEN f.validation_status = 'VALIDATED'
                                    THEN et.run_id END) AS last_validated_run,
                           COUNT(DISTINCT f.id) FILTER (
                               WHERE f.validation_status = 'VALIDATED'
                           ) AS validated_total
                    FROM execution_telemetry et
                    LEFT JOIN findings f ON f.run_id = et.run_id
                        AND f.affected_target = et.target_endpoint
                    WHERE et.agent_specialty IS NOT NULL
                    GROUP BY et.agent_specialty
                    HAVING COUNT(DISTINCT et.run_id) >= :min_runs
                )
                SELECT agent_specialty, runs_participated,
                       last_validated_run, validated_total
                FROM specialty_runs
                WHERE validated_total = 0
                ORDER BY runs_participated DESC
            """), {"min_runs": _MIN_RUNS_FOR_EVALUATION}).fetchall()

            proposals = []
            for row in rows:
                proposals.append({
                    "name": row[0],
                    "reason": (
                        f"Specialty '{row[0]}' has participated in {row[1]} runs "
                        f"with zero validated findings."
                    ),
                    "last_finding_run": row[2],
                    "runs_without_findings": int(row[1] or 0),
                })

            if proposals:
                self._persist_proposals("deprecated_specializations", proposals)
                logger.info(
                    "ArchitectureEvolver: %d specialties proposed for deprecation",
                    len(proposals),
                )

            return proposals

        except Exception as exc:
            logger.warning(
                "ArchitectureEvolver.propose_deprecated_specializations error: %s", exc,
            )
            try:
                self._db.rollback()
            except Exception:
                pass
            return []

    # ------------------------------------------------------------------
    # 4. Propose new discovery types
    # ------------------------------------------------------------------

    def propose_discovery_types(self) -> List[Dict[str, Any]]:
        """Analyze swarm discoveries for patterns not matching existing types.

        Looks at discovery titles and categories that appear frequently
        but don't map to known _TYPE_PRIORITY entries, and proposes new
        discovery types with routing suggestions.

        Returns:
            List of proposals with type_name, frequency, example_titles,
            and suggested_routing.
        """
        try:
            rows = self._db.execute(sa_text("""
                SELECT discovery_type,
                       COUNT(*) AS frequency,
                       ARRAY_AGG(DISTINCT LEFT(title, 80) ORDER BY LEFT(title, 80))
                           AS example_titles
                FROM swarm_discoveries
                WHERE created_at > NOW() - INTERVAL '90 days'
                  AND discovery_type IS NOT NULL
                GROUP BY discovery_type
                HAVING COUNT(*) >= 3
                ORDER BY frequency DESC
                LIMIT 20
            """)).fetchall()

            # Get known types from the codebase (approximate via DB)
            known_row = self._db.execute(sa_text("""
                SELECT DISTINCT discovery_type
                FROM swarm_discoveries
                WHERE created_at < NOW() - INTERVAL '90 days'
            """)).fetchall()
            known_types = {r[0] for r in known_row if r[0]}

            proposals = []
            for row in rows:
                dtype = row[0]
                if dtype in known_types:
                    continue  # Already established

                examples = row[2] if row[2] else []
                proposals.append({
                    "type_name": dtype,
                    "frequency": int(row[1] or 0),
                    "example_titles": examples[:5],
                    "suggested_routing": self._suggest_routing(dtype),
                })

            if proposals:
                self._persist_proposals("new_discovery_types", proposals)
                logger.info(
                    "ArchitectureEvolver: %d new discovery types proposed",
                    len(proposals),
                )

            return proposals

        except Exception as exc:
            logger.warning(
                "ArchitectureEvolver.propose_discovery_types error: %s", exc,
            )
            try:
                self._db.rollback()
            except Exception:
                pass
            return []

    @staticmethod
    def _suggest_routing(discovery_type: str) -> Dict[str, Any]:
        """Heuristic routing suggestion for a new discovery type."""
        dt_lower = discovery_type.lower()

        if any(kw in dt_lower for kw in ("vuln", "exploit", "inject", "xss")):
            return {"priority": "high", "route_to": "ATTACK_DIVISION"}
        elif any(kw in dt_lower for kw in ("recon", "subdomain", "port", "dns")):
            return {"priority": "medium", "route_to": "RECON_DIVISION"}
        elif any(kw in dt_lower for kw in ("config", "header", "tls", "cert")):
            return {"priority": "low", "route_to": "ENUM_DIVISION"}
        else:
            return {"priority": "medium", "route_to": "GENERAL"}

    # ------------------------------------------------------------------
    # 5. Should-run gate
    # ------------------------------------------------------------------

    def should_run(self) -> bool:
        """Check whether enough runs have completed since the last evolution.

        Returns True if the count of completed runs since the last
        recorded evolution exceeds ARCHITECTURE_EVOLUTION_CYCLE_RUNS.
        """
        if not self._enabled:
            return False

        try:
            row = self._db.execute(sa_text("""
                SELECT memory_value FROM client_memory
                WHERE customer_id = '__system__' AND memory_key = :key
            """), {"key": _LAST_RUN_KEY}).fetchone()

            last_run_id = None
            if row and row[0]:
                data = json.loads(row[0]) if isinstance(row[0], str) else row[0]
                last_run_id = data.get("last_run_id") if isinstance(data, dict) else None

            if last_run_id:
                count_row = self._db.execute(sa_text("""
                    SELECT COUNT(*) FROM runs
                    WHERE status = 'COMPLETED'
                      AND completed_at > (
                          SELECT completed_at FROM runs WHERE id = :last_id
                      )
                """), {"last_id": last_run_id}).fetchone()
                completed_since = int(count_row[0]) if count_row else 0
            else:
                count_row = self._db.execute(sa_text(
                    "SELECT COUNT(*) FROM runs WHERE status = 'COMPLETED'"
                )).fetchone()
                completed_since = int(count_row[0]) if count_row else 0

            return completed_since >= ARCHITECTURE_EVOLUTION_CYCLE_RUNS

        except Exception as exc:
            logger.debug("ArchitectureEvolver.should_run check failed: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass
            return False

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _persist_proposals(
        self, category: str, proposals: List[Dict[str, Any]],
    ) -> None:
        """Append proposals to the ARCHITECTURE_PROPOSALS client_memory entry."""
        if not proposals:
            return

        try:
            existing_row = self._db.execute(sa_text("""
                SELECT memory_value FROM client_memory
                WHERE customer_id = '__system__' AND memory_key = :key
            """), {"key": _PROPOSALS_KEY}).fetchone()

            all_proposals: Dict[str, Any] = {}
            if existing_row and existing_row[0]:
                raw = json.loads(existing_row[0]) if isinstance(existing_row[0], str) else existing_row[0]
                if isinstance(raw, dict):
                    all_proposals = raw

            all_proposals[category] = {
                "proposals": proposals,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            }

            value = json.dumps(all_proposals, default=str)

            self._db.execute(sa_text("""
                INSERT INTO client_memory (customer_id, memory_key, memory_value, updated_at)
                VALUES ('__system__', :key, :val, NOW())
                ON CONFLICT (customer_id, memory_key)
                DO UPDATE SET memory_value = :val, updated_at = NOW()
            """), {"key": _PROPOSALS_KEY, "val": value})
            self._db.commit()

        except Exception as exc:
            logger.debug("Failed to persist architecture proposals: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass

    def mark_completed(self, run_id: str) -> None:
        """Record that the evolver ran after this run_id."""
        entry = {
            "last_run_id": run_id,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        value = json.dumps(entry, default=str)

        try:
            self._db.execute(sa_text("""
                INSERT INTO client_memory (customer_id, memory_key, memory_value, updated_at)
                VALUES ('__system__', :key, :val, NOW())
                ON CONFLICT (customer_id, memory_key)
                DO UPDATE SET memory_value = :val, updated_at = NOW()
            """), {"key": _LAST_RUN_KEY, "val": value})
            self._db.commit()
        except Exception as exc:
            logger.debug("Failed to mark architecture evolution completion: %s", exc)
            try:
                self._db.rollback()
            except Exception:
                pass
