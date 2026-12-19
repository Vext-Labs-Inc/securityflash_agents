"""Build mission brief and cross-run learnings for agent context.

Pure-function extraction from SwarmManager._build_mission_brief()
and SwarmManager._build_cross_run_learnings().
"""
import json
import logging
import os
from typing import Optional

from sqlalchemy import text as sa_text

logger = logging.getLogger(__name__)


def build_mission_brief(db, run) -> str:
    """Build a mission brief from project/scope data for agent context.

    Determines engagement type and builds a structured brief for agents.
    """
    scope = getattr(run, "scope", {}) or {}
    start_url = scope.get("start_url", scope.get("target_url", ""))
    allowed_domains = _extract_allowed_domains(scope)

    # Query project data
    project_name = ""
    target_url = ""
    rules_of_engagement = ""
    try:
        row = db.execute(sa_text(
            "SELECT name, customer_id, target_url, rules_of_engagement "
            "FROM projects WHERE id = :pid"
        ), {"pid": str(run.project_id)}).fetchone()
        if row:
            project_name = row[0] or ""
            target_url = row[2] or ""
            rules_of_engagement = row[3] or ""
    except Exception as e:
        logger.debug("Could not load project data: %s", e)

    # Scope constraints
    scope_type = scope.get("scope_type", "web_app")
    attack_vectors_allowed = scope.get("attack_vectors_allowed", [])
    attack_vectors_prohibited = scope.get("attack_vectors_prohibited", [])
    approved_tools = scope.get("approved_tools", [])

    if not scope_type and run.scope_id:
        try:
            scope_row = db.execute(sa_text(
                "SELECT scope_json FROM scopes WHERE id = :sid"
            ), {"sid": str(run.scope_id)}).fetchone()
            if scope_row and scope_row[0]:
                scope_json = scope_row[0] if isinstance(scope_row[0], dict) else json.loads(scope_row[0])
                scope_type = scope_json.get("scope_type", "web_app")
                attack_vectors_allowed = scope_json.get("attack_vectors_allowed", [])
                attack_vectors_prohibited = scope_json.get("attack_vectors_prohibited", [])
                approved_tools = scope_json.get("approved_tools", [])
        except Exception:
            pass

    engagement_type = _get_engagement_type(run)

    brief_parts = [
        f"ENGAGEMENT TYPE: {engagement_type.upper().replace('_', ' ')}",
        f"PROJECT: {project_name}" if project_name else "",
        f"TARGET: {start_url or target_url}",
        f"SCOPE TYPE: {scope_type}",
        f"ALLOWED DOMAINS: {', '.join(allowed_domains[:10])}" if allowed_domains else "",
    ]

    if rules_of_engagement:
        brief_parts.append(f"RULES OF ENGAGEMENT: {rules_of_engagement[:500]}")
    if attack_vectors_allowed:
        brief_parts.append(f"ALLOWED VECTORS: {', '.join(attack_vectors_allowed[:10])}")
    if attack_vectors_prohibited:
        brief_parts.append(f"PROHIBITED VECTORS: {', '.join(attack_vectors_prohibited[:10])}")
    if approved_tools:
        brief_parts.append(f"APPROVED TOOLS: {', '.join(approved_tools[:10])}")

    run_objective = getattr(run, "objective", None) or ""
    if run_objective:
        brief_parts.append(f"OBJECTIVE: {run_objective[:2000]}")

    # Engagement-specific instructions
    if engagement_type == "ctf":
        if run_objective:
            brief_parts.append(
                "INSTRUCTIONS: CTF mode. Follow the OBJECTIVE above precisely. "
                "Prioritize exploitation depth and flag extraction provenance."
            )
        else:
            brief_parts.append(
                "INSTRUCTIONS: CTF objective. Prioritize exploitation depth and flag extraction provenance."
            )
    elif engagement_type == "bug_bounty":
        brief_parts.append(
            "INSTRUCTIONS: Bug bounty program. Focus on high-severity findings eligible for bounty. "
            "Respect rate limits. Do NOT test DoS, social engineering, or physical access."
        )
    elif engagement_type == "client_compliance":
        frameworks = getattr(run, "compliance_frameworks", None) or []
        if frameworks:
            brief_parts.append(f"COMPLIANCE FRAMEWORKS: {', '.join(str(f) for f in frameworks[:10])}")
        brief_parts.append(
            "INSTRUCTIONS: Client compliance engagement. Map findings to framework controls "
            "and preserve evidence traceability."
        )

    # Inject latest retrospective
    try:
        _cid = db.execute(sa_text(
            "SELECT customer_id FROM projects WHERE id = :pid"
        ), {"pid": str(run.project_id)}).fetchone()
        if _cid and _cid[0]:
            _retro_row = db.execute(sa_text(
                "SELECT memory_value FROM client_memory "
                "WHERE customer_id = :cid AND memory_key = 'RUN_RETROSPECTIVE'"
            ), {"cid": _cid[0]}).fetchone()
            if _retro_row and _retro_row[0]:
                _retro_data = json.loads(_retro_row[0]) if isinstance(_retro_row[0], str) else _retro_row[0]
                if isinstance(_retro_data, list) and _retro_data:
                    _excerpt = _retro_data[-1].get("retrospective", "")[:500]
                    if _excerpt:
                        brief_parts.append(f"\nPREVIOUS RUN INSIGHTS: {_excerpt}")
    except Exception:
        pass

    return "\n".join(p for p in brief_parts if p)


def build_cross_run_learnings(db, run) -> str:
    """Build cross-run intelligence from client_memory for agent prompt injection.

    Reads SUCCESSFUL_BYPASSES, HARDENED_PATTERNS, TECHNIQUE_EFFECTIVENESS, and
    RUN_RETROSPECTIVE. Returns formatted text block (max ~3KB).
    """
    try:
        customer_id = _get_customer_id(db, run)
        if not customer_id:
            return ""

        sections = []

        # Previous run retrospective
        retro_row = db.execute(sa_text(
            "SELECT memory_value FROM client_memory "
            "WHERE customer_id = :cid AND memory_key = 'RUN_RETROSPECTIVE'"
        ), {"cid": customer_id}).fetchone()
        if retro_row and retro_row[0]:
            retro_data = json.loads(retro_row[0]) if isinstance(retro_row[0], str) else retro_row[0]
            if isinstance(retro_data, list) and retro_data:
                latest = retro_data[-1].get("retrospective", "")[:800]
                if latest:
                    sections.append(f"=== PREVIOUS RUN INSIGHTS ===\n{latest}")

        # Successful bypasses
        bypass_row = db.execute(sa_text(
            "SELECT memory_value FROM client_memory "
            "WHERE customer_id = :cid AND memory_key = 'SUCCESSFUL_BYPASSES'"
        ), {"cid": customer_id}).fetchone()
        if bypass_row and bypass_row[0]:
            bypass_data = json.loads(bypass_row[0]) if isinstance(bypass_row[0], str) else bypass_row[0]
            if isinstance(bypass_data, list) and bypass_data:
                lines = []
                for b in bypass_data[:10]:
                    fc = b.get("failure_class_bypassed", "?")
                    at = b.get("action_type", "?")
                    ep = b.get("target_endpoint_pattern", "?")[:50]
                    rd = b.get("adaptation_round", "?")
                    lines.append(f"- {fc} bypassed via {at} on {ep} (round {rd})")
                sections.append(
                    "=== WORKING BYPASSES (proven against this target) ===\n"
                    + "\n".join(lines)
                )

        # Hardened patterns
        hardened_row = db.execute(sa_text(
            "SELECT memory_value FROM client_memory "
            "WHERE customer_id = :cid AND memory_key = 'HARDENED_PATTERNS'"
        ), {"cid": customer_id}).fetchone()
        if hardened_row and hardened_row[0]:
            hardened_data = json.loads(hardened_row[0]) if isinstance(hardened_row[0], str) else hardened_row[0]
            if isinstance(hardened_data, list) and hardened_data:
                lines = []
                for h in hardened_data[:8]:
                    ep = h.get("endpoint_pattern", "?")[:50]
                    attempts = h.get("total_attempts", "?")
                    fcs = ", ".join(h.get("failure_classes", [])[:3])
                    lines.append(f"- {ep} ({attempts} attempts, failures: {fcs})")
                sections.append(
                    "=== HARDENED ENDPOINTS (low priority — resist all techniques) ===\n"
                    + "\n".join(lines)
                )

        # Technique effectiveness
        eff_row = db.execute(sa_text(
            "SELECT memory_value FROM client_memory "
            "WHERE customer_id = :cid AND memory_key = 'TECHNIQUE_EFFECTIVENESS'"
        ), {"cid": customer_id}).fetchone()
        if eff_row and eff_row[0]:
            eff_data = json.loads(eff_row[0]) if isinstance(eff_row[0], str) else eff_row[0]
            if isinstance(eff_data, dict):
                lines = []
                sorted_techs = sorted(eff_data.items(), key=lambda x: x[1].get("success_rate", 0), reverse=True)
                for tech, stats in sorted_techs[:8]:
                    sr = stats.get("success_rate", 0)
                    total = stats.get("total", 0)
                    lines.append(f"- {tech}: {sr:.0%} success ({total} attempts)")
                if lines:
                    sections.append(
                        "=== TECHNIQUE EFFECTIVENESS ===\n"
                        + "\n".join(lines)
                    )

        result = "\n\n".join(sections)
        # Cap at ~3KB
        return result[:3072]
    except Exception as e:
        logger.debug("Cross-run learnings failed: %s", e)
        return ""


def build_zeroday_intelligence(db, run) -> str:
    """Load zero-day patterns relevant to this target's tech stack.

    Called during mission brief assembly. Injects generalized patterns
    from the zero-day hunter daemon as testable hypotheses for per-run agents.
    """
    try:
        # Get technologies from scope or previous recon
        scope = getattr(run, "scope", None) or {}
        if isinstance(scope, str):
            scope = json.loads(scope)

        technologies = []
        for key in ("technologies", "tech_stack", "frameworks"):
            techs = scope.get(key, [])
            if isinstance(techs, list):
                technologies.extend(t.lower() for t in techs if isinstance(t, str))

        if not technologies:
            # Try to get from target URL hints
            target_url = scope.get("target_url", scope.get("start_url", "")).lower()
            hints = {
                "wordpress": "wordpress", "django": "django", "laravel": "laravel",
                "rails": "ruby_on_rails", "express": "express", "spring": "spring_boot",
                "graphql": "graphql", ".php": "php", ".aspx": "aspnet",
            }
            for hint, tech in hints.items():
                if hint in target_url:
                    technologies.append(tech)

        if not technologies:
            technologies = ["generic_web"]

        # Query patterns matching this tech stack
        placeholders = ", ".join(f":t{i}" for i in range(len(technologies)))
        params = {f"t{i}": f"%{t}%" for i, t in enumerate(technologies)}
        params["min_confirms"] = 1

        rows = db.execute(sa_text(f"""
            SELECT vuln_class, technology_match, detection_heuristic, test_procedure,
                   sample_payload, severity, confirmation_count, false_positive_count
            FROM zeroday_patterns
            WHERE confirmation_count >= :min_confirms
              AND ({" OR ".join(f"technology_match ILIKE :t{i}" for i in range(len(technologies)))})
            ORDER BY confirmation_count DESC
            LIMIT 10
        """), params).fetchall()

        if not rows:
            return ""

        lines = ["=== ZERO-DAY PATTERNS (from continuous hunting — test these hypotheses) ==="]
        for r in rows:
            confidence = r[6] / max(r[6] + r[7], 1)
            lines.append(
                f"- [{r[5].upper()}] {r[0]} on {r[1]} "
                f"(confirmed {r[6]}x, {confidence:.0%} confidence)"
            )
            lines.append(f"  Detect: {r[2][:200]}")
            lines.append(f"  Test: {r[3][:200]}")
            if r[4]:
                lines.append(f"  Payload hint: {r[4][:150]}")

        result = "\n".join(lines)
        return result[:2048]
    except Exception as e:
        logger.debug("Zero-day intelligence failed: %s", e)
        return ""


# ── HELPERS ──

def _get_customer_id(db, run) -> Optional[str]:
    """Get customer_id for a run (via project)."""
    try:
        row = db.execute(sa_text(
            "SELECT customer_id FROM projects WHERE id = :pid"
        ), {"pid": str(run.project_id)}).fetchone()
        cid = row[0] if row else None
        return cid or str(run.project_id)
    except Exception:
        return str(run.project_id) if run.project_id else None


def _get_engagement_type(run) -> str:
    """Get engagement type string for mission brief."""
    intent = getattr(run, "engagement_intent", None)
    if hasattr(intent, "value"):
        intent = intent.value
    raw = str(intent or "").strip().upper()
    if raw in ("CTF", "CTF_FLAG", "CTF_HUNTER", "CTF_EXPLOIT"):
        return "ctf"
    if raw in ("CLIENT", "CLIENT_COMPLIANCE", "COMPLIANCE"):
        return "client_compliance"
    return "bug_bounty"


def _extract_allowed_domains(scope: dict) -> list:
    """Extract allowed domains from scope JSON."""
    if not scope:
        return []
    domains = list(scope.get("allowed_domains", []))
    domains.extend(scope.get("domains", []))
    for target in scope.get("targets", []):
        if isinstance(target, dict):
            value = target.get("value", "")
            if value and target.get("type") in ("domain", "web_app", "url", "wildcard", None):
                if value.startswith("https://"):
                    value = value[len("https://"):]
                elif value.startswith("http://"):
                    value = value[len("http://"):]
                domains.append(value)
    from urllib.parse import urlparse
    for url_key in ("start_url", "target_url", "base_url"):
        url_val = scope.get(url_key, "")
        if url_val and "://" in url_val:
            parsed = urlparse(url_val)
            if parsed.hostname:
                domains.append(parsed.hostname)
    seen = set()
    unique = []
    for d in domains:
        if d and d not in seen:
            seen.add(d)
            unique.append(d)
    return unique
