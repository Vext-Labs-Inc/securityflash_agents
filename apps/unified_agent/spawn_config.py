"""
Sub-Agent Spawn Configuration — budget constraints and auto-trigger registry.

Budget is tracked via Redis atomic counters per run:
  sub_budget:{run_id}:total_spawned     — total sub-agents spawned this run
  sub_budget:{run_id}:active_count      — currently running sub-agents
  sub_budget:{run_id}:parent:{agent_id}:spawned — per-parent counter
"""
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class SpawnBudget:
    """Resource limits for sub-agent spawning."""
    max_sub_agents_per_parent: int = 5
    max_sub_agents_per_run: int = 30
    max_concurrent_sub_agents: int = 10
    cooldown_between_spawns_sec: int = 10

    @classmethod
    def from_env(cls) -> "SpawnBudget":
        return cls(
            max_sub_agents_per_parent=int(os.getenv("MAX_SUB_AGENTS_PER_PARENT", "5")),
            max_sub_agents_per_run=int(os.getenv("MAX_SUB_AGENTS_PER_RUN", "30")),
            max_concurrent_sub_agents=int(os.getenv("MAX_CONCURRENT_SUB_AGENTS", "10")),
            cooldown_between_spawns_sec=int(os.getenv("SUB_AGENT_COOLDOWN_SEC", "10")),
        )


@dataclass
class SpawnTrigger:
    """Defines when a parent agent should auto-spawn a sub-agent."""
    subspecialty: str               # which sub-specialty to spawn
    trigger_type: str               # "discovery" | "finding" | "threshold"
    match_conditions: Dict[str, Any] = field(default_factory=dict)
    priority: int = 0               # higher = spawn first when budget constrained
    auto_spawn: bool = True         # if False, LLM must decide (not auto-triggered)


def _match_contains(value: str, patterns: List[str]) -> bool:
    """Check if value contains any of the patterns (case-insensitive)."""
    val_lower = value.lower()
    return any(p.lower() in val_lower for p in patterns)


def check_trigger_match(trigger: SpawnTrigger, event: Dict[str, Any]) -> bool:
    """Check if an event matches a trigger's conditions."""
    conditions = trigger.match_conditions

    # Check technology name contains
    if "technology_name_contains" in conditions:
        tech = event.get("technology", "") or event.get("tech_stack", "")
        if isinstance(tech, list):
            tech = " ".join(tech)
        if not _match_contains(str(tech), conditions["technology_name_contains"]):
            return False

    # Check URL path contains
    if "url_path_contains" in conditions:
        url = event.get("url", "") or event.get("target_url", "") or event.get("endpoint", "")
        if not _match_contains(str(url), conditions["url_path_contains"]):
            return False

    # Check finding type
    if "finding_type" in conditions:
        ftype = event.get("type", "") or event.get("finding_type", "") or event.get("vulnerability_type", "")
        if ftype.lower() not in [t.lower() for t in conditions["finding_type"]]:
            return False

    # Check confirmed status
    if "confirmed" in conditions:
        if event.get("confirmed") != conditions["confirmed"]:
            return False

    # Check vuln type for validation
    if "vuln_type_contains" in conditions:
        vtype = event.get("vulnerability_type", "") or event.get("type", "")
        if not _match_contains(str(vtype), conditions["vuln_type_contains"]):
            return False

    # Check WAF block count threshold
    if "min_waf_blocks" in conditions:
        blocks = event.get("waf_block_count", 0)
        if blocks < conditions["min_waf_blocks"]:
            return False

    return True


# ============================================================================
# SPAWN TRIGGER REGISTRY
# Maps (parent_specialty, event_type) -> list of SpawnTrigger
# ============================================================================

SPAWN_TRIGGER_REGISTRY: Dict[tuple, List[SpawnTrigger]] = {
    # ── RECON triggers ──
    ("recon", "discovery"): [
        SpawnTrigger(
            "wordpress_deep_enumerator", "discovery",
            {"technology_name_contains": ["wordpress", "wp-json", "wp-content"]},
            priority=8,
        ),
        SpawnTrigger(
            "graphql_introspection_specialist", "discovery",
            {"url_path_contains": ["/graphql", "/graphiql", "/gql"]},
            priority=7,
        ),
        SpawnTrigger(
            "openapi_endpoint_mapper", "discovery",
            {"url_path_contains": ["/swagger", "/openapi", "/api-docs", "/v2/api-docs", "/v3/api-docs"]},
            priority=6,
        ),
    ],
    ("asset_inventory", "discovery"): [
        SpawnTrigger(
            "wordpress_deep_enumerator", "discovery",
            {"technology_name_contains": ["wordpress", "wp-json", "wp-content"]},
            priority=8,
        ),
    ],
    ("enumerator", "discovery"): [
        SpawnTrigger(
            "wordpress_deep_enumerator", "discovery",
            {"technology_name_contains": ["wordpress", "wp-json", "wp-content"]},
            priority=8,
        ),
    ],
    ("api", "discovery"): [
        SpawnTrigger(
            "graphql_introspection_specialist", "discovery",
            {"url_path_contains": ["/graphql", "/graphiql", "/gql"]},
            priority=7,
        ),
        SpawnTrigger(
            "openapi_endpoint_mapper", "discovery",
            {"url_path_contains": ["/swagger", "/openapi", "/api-docs"]},
            priority=6,
        ),
    ],

    # ── ATTACK triggers ──
    ("injection", "finding"): [
        SpawnTrigger(
            "sqli_data_extractor", "finding",
            {"finding_type": ["sqli", "sql_injection", "blind_sqli"], "confirmed": True},
            priority=10,
        ),
    ],
    ("xss", "finding"): [
        SpawnTrigger(
            "xss_impact_demonstrator", "finding",
            {"finding_type": ["xss", "xss_reflected", "xss_stored", "dom_xss"], "confirmed": True},
            priority=9,
        ),
    ],
    ("client_side", "finding"): [
        SpawnTrigger(
            "xss_impact_demonstrator", "finding",
            {"finding_type": ["xss", "xss_reflected", "xss_stored", "dom_xss"], "confirmed": True},
            priority=9,
        ),
    ],
    ("auth", "finding"): [
        SpawnTrigger(
            "jwt_exploitation_specialist", "finding",
            {"finding_type": ["jwt_weakness", "jwt_misconfiguration", "weak_jwt"], "confirmed": True},
            priority=8,
        ),
    ],
    ("access_control", "finding"): [
        SpawnTrigger(
            "jwt_exploitation_specialist", "finding",
            {"finding_type": ["jwt_weakness", "jwt_misconfiguration"], "confirmed": True},
            priority=8,
        ),
    ],

    # ── WAF bypass triggers (any parent can trigger) ──
    ("waf_bypass", "threshold"): [
        SpawnTrigger(
            "waf_targeted_bypass", "threshold",
            {"min_waf_blocks": 10},
            priority=5,
        ),
    ],
    ("injection", "threshold"): [
        SpawnTrigger(
            "waf_targeted_bypass", "threshold",
            {"min_waf_blocks": 15},
            priority=4,
        ),
    ],
    ("xss", "threshold"): [
        SpawnTrigger(
            "waf_targeted_bypass", "threshold",
            {"min_waf_blocks": 15},
            priority=4,
        ),
    ],
    ("scanner", "threshold"): [
        SpawnTrigger(
            "waf_targeted_bypass", "threshold",
            {"min_waf_blocks": 20},
            priority=3,
        ),
    ],
}


def get_auto_spawn_triggers(
    parent_specialty: str,
    event_type: str,
    event: Dict[str, Any],
) -> List[SpawnTrigger]:
    """Get matching auto-spawn triggers for a parent specialty and event.

    Args:
        parent_specialty: The parent agent's specialty name (e.g., "injection")
        event_type: The type of event ("discovery", "finding", "threshold")
        event: The event data dict with fields to match against trigger conditions

    Returns:
        List of matching SpawnTrigger objects, sorted by priority (highest first)
    """
    key = (parent_specialty, event_type)
    triggers = SPAWN_TRIGGER_REGISTRY.get(key, [])

    matched = []
    for trigger in triggers:
        if trigger.auto_spawn and check_trigger_match(trigger, event):
            matched.append(trigger)

    # Sort by priority (highest first)
    matched.sort(key=lambda t: t.priority, reverse=True)
    return matched
