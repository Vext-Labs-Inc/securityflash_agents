"""
Differential Analyzer — Compares attack surfaces between pentest runs.

Loads the previous run's attack surface snapshot from client_memory
(key: ATTACK_SURFACE_SNAPSHOT) and compares it with the current run's
discovered surface to identify deltas: new endpoints, removed endpoints,
changed technologies, new subdomains, new parameters, and regressed findings.

The computed delta is formatted as a concise markdown section and injected
into agent mission briefs so agents focus effort on what actually changed
rather than re-testing the entire surface.

At run finalization, the current surface is serialized and saved back to
client_memory so the next run can use it as its baseline.

Feature flag: VEXT_DIFFERENTIAL_ANALYSIS_ENABLED (default false).
"""
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

# ── Feature Flag ─────────────────────────────────────────────────────────────

DIFFERENTIAL_ANALYSIS_ENABLED = os.getenv(
    "VEXT_DIFFERENTIAL_ANALYSIS_ENABLED", "false"
).lower() in ("true", "1", "yes")

# client_memory key used for snapshot persistence
SNAPSHOT_MEMORY_KEY = "ATTACK_SURFACE_SNAPSHOT"

# Maximum number of items to include in the mission brief section to avoid
# blowing up the agent context window.
_MAX_BRIEF_ENDPOINTS = 50
_MAX_BRIEF_SUBDOMAINS = 30
_MAX_BRIEF_TECHNOLOGIES = 30
_MAX_BRIEF_PARAMETERS = 40


# ── Data Structures ──────────────────────────────────────────────────────────


@dataclass
class AttackSurfaceSnapshot:
    """Point-in-time capture of a target's attack surface.

    Stored in client_memory as JSON so the next run can compute deltas.

    Attributes:
        endpoints: Set of "METHOD /path" strings (e.g. "GET /api/v1/users").
        technologies: Mapping of technology name to detected version string.
            Version may be empty string if only the tech was fingerprinted.
        subdomains: Set of discovered subdomains (FQDNs).
        parameters: Mapping of endpoint key ("METHOD /path") to set of
            parameter names observed on that endpoint.
        findings_count: Total number of validated findings in the run.
        timestamp: ISO-8601 timestamp of when the snapshot was captured.
    """

    endpoints: Set[str] = field(default_factory=set)
    technologies: Dict[str, str] = field(default_factory=dict)
    subdomains: Set[str] = field(default_factory=set)
    parameters: Dict[str, Set[str]] = field(default_factory=dict)
    findings_count: int = 0
    timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "endpoints": sorted(self.endpoints),
            "technologies": self.technologies,
            "subdomains": sorted(self.subdomains),
            "parameters": {
                k: sorted(v) for k, v in self.parameters.items()
            },
            "findings_count": self.findings_count,
            "timestamp": self.timestamp,
        }


@dataclass
class SurfaceDelta:
    """Differences between two attack surface snapshots.

    Attributes:
        new_endpoints: Endpoints present in current but not in previous.
        removed_endpoints: Endpoints present in previous but not in current.
        changed_technologies: List of (tech, old_version, new_version) tuples
            for technologies whose version changed between runs.
        new_subdomains: Subdomains discovered in current but not in previous.
        new_parameters: Mapping of endpoint to set of newly observed params.
        regressed_findings: Number of findings that decreased between runs
            (positive int means current has fewer findings than previous).
    """

    new_endpoints: Set[str] = field(default_factory=set)
    removed_endpoints: Set[str] = field(default_factory=set)
    changed_technologies: List[Tuple[str, str, str]] = field(default_factory=list)
    new_subdomains: Set[str] = field(default_factory=set)
    new_parameters: Dict[str, Set[str]] = field(default_factory=dict)
    regressed_findings: int = 0

    @property
    def has_changes(self) -> bool:
        """Return True if any delta was detected."""
        return bool(
            self.new_endpoints
            or self.removed_endpoints
            or self.changed_technologies
            or self.new_subdomains
            or self.new_parameters
            or self.regressed_findings > 0
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "new_endpoints": sorted(self.new_endpoints),
            "removed_endpoints": sorted(self.removed_endpoints),
            "changed_technologies": [
                {"tech": t, "old_version": o, "new_version": n}
                for t, o, n in self.changed_technologies
            ],
            "new_subdomains": sorted(self.new_subdomains),
            "new_parameters": {
                k: sorted(v) for k, v in self.new_parameters.items()
            },
            "regressed_findings": self.regressed_findings,
        }


# ── Core Logic ───────────────────────────────────────────────────────────────


def compute_delta(
    previous: AttackSurfaceSnapshot,
    current: AttackSurfaceSnapshot,
) -> SurfaceDelta:
    """Compute the difference between two attack surface snapshots.

    Args:
        previous: The baseline snapshot (from the last completed run).
        current: The snapshot from the current run's discovery phase.

    Returns:
        A SurfaceDelta describing everything that changed.
    """
    delta = SurfaceDelta()

    # Endpoint diff
    delta.new_endpoints = current.endpoints - previous.endpoints
    delta.removed_endpoints = previous.endpoints - current.endpoints

    # Technology version changes
    all_techs = set(previous.technologies.keys()) | set(current.technologies.keys())
    for tech in sorted(all_techs):
        old_ver = previous.technologies.get(tech, "")
        new_ver = current.technologies.get(tech, "")
        if old_ver != new_ver and tech in current.technologies:
            delta.changed_technologies.append((tech, old_ver, new_ver))

    # Subdomain diff
    delta.new_subdomains = current.subdomains - previous.subdomains

    # Parameter diff — only report genuinely new params per endpoint
    for endpoint, current_params in current.parameters.items():
        previous_params = previous.parameters.get(endpoint, set())
        new_params = current_params - previous_params
        if new_params:
            delta.new_parameters[endpoint] = new_params

    # Finding regression — positive number means findings dropped
    if previous.findings_count > current.findings_count:
        delta.regressed_findings = previous.findings_count - current.findings_count

    logger.info(
        "Differential analysis complete: +%d/-%d endpoints, %d tech changes, "
        "+%d subdomains, %d param changes, %d regressed findings",
        len(delta.new_endpoints),
        len(delta.removed_endpoints),
        len(delta.changed_technologies),
        len(delta.new_subdomains),
        len(delta.new_parameters),
        delta.regressed_findings,
    )

    return delta


# ── Mission Brief Formatting ─────────────────────────────────────────────────


def format_delta_for_mission_brief(delta: SurfaceDelta) -> str:
    """Format a SurfaceDelta as a concise markdown section for agent prompts.

    The output is designed to be injected directly into the agent's mission
    brief so it knows where the attack surface shifted since the last run.
    Sections with no changes are omitted entirely.

    Args:
        delta: The computed surface delta.

    Returns:
        A markdown string, or empty string if there are no changes.
    """
    if not delta.has_changes:
        return ""

    sections: List[str] = []
    sections.append("## Attack Surface Changes Since Last Run")
    sections.append(
        "Focus your testing on these deltas — they represent the highest-value "
        "targets because the surface has shifted."
    )

    if delta.new_endpoints:
        items = sorted(delta.new_endpoints)[:_MAX_BRIEF_ENDPOINTS]
        sections.append(f"\n### New Endpoints ({len(delta.new_endpoints)} total)")
        for ep in items:
            sections.append(f"- `{ep}`")
        if len(delta.new_endpoints) > _MAX_BRIEF_ENDPOINTS:
            sections.append(
                f"- ... and {len(delta.new_endpoints) - _MAX_BRIEF_ENDPOINTS} more"
            )

    if delta.removed_endpoints:
        items = sorted(delta.removed_endpoints)[:_MAX_BRIEF_ENDPOINTS]
        sections.append(
            f"\n### Removed Endpoints ({len(delta.removed_endpoints)} total)"
        )
        sections.append(
            "These endpoints were present last run but are now gone. "
            "Check if functionality moved elsewhere."
        )
        for ep in items:
            sections.append(f"- ~~`{ep}`~~")
        if len(delta.removed_endpoints) > _MAX_BRIEF_ENDPOINTS:
            sections.append(
                f"- ... and {len(delta.removed_endpoints) - _MAX_BRIEF_ENDPOINTS} more"
            )

    if delta.changed_technologies:
        items = delta.changed_technologies[:_MAX_BRIEF_TECHNOLOGIES]
        sections.append(
            f"\n### Technology Changes ({len(delta.changed_technologies)} total)"
        )
        sections.append(
            "Version changes may introduce new vulnerabilities. "
            "Prioritize CVE checks for upgraded components."
        )
        for tech, old_ver, new_ver in items:
            old_label = old_ver if old_ver else "(new)"
            new_label = new_ver if new_ver else "(unknown version)"
            sections.append(f"- **{tech}**: {old_label} -> {new_label}")

    if delta.new_subdomains:
        items = sorted(delta.new_subdomains)[:_MAX_BRIEF_SUBDOMAINS]
        sections.append(
            f"\n### New Subdomains ({len(delta.new_subdomains)} total)"
        )
        for sub in items:
            sections.append(f"- `{sub}`")
        if len(delta.new_subdomains) > _MAX_BRIEF_SUBDOMAINS:
            sections.append(
                f"- ... and {len(delta.new_subdomains) - _MAX_BRIEF_SUBDOMAINS} more"
            )

    if delta.new_parameters:
        total_params = sum(len(v) for v in delta.new_parameters.values())
        items = sorted(delta.new_parameters.items())[:_MAX_BRIEF_PARAMETERS]
        sections.append(f"\n### New Parameters ({total_params} total across endpoints)")
        sections.append(
            "New parameters are prime injection targets. Test each for "
            "SQLi, XSS, SSRF, and command injection."
        )
        for endpoint, params in items:
            params_str = ", ".join(f"`{p}`" for p in sorted(params))
            sections.append(f"- `{endpoint}`: {params_str}")

    if delta.regressed_findings > 0:
        sections.append(f"\n### Regressed Findings ({delta.regressed_findings})")
        sections.append(
            f"The previous run had {delta.regressed_findings} more validated findings "
            "than the current surface shows. Retest previously-found vulnerabilities "
            "to confirm they are truly fixed, not just relocated."
        )

    return "\n".join(sections)


# ── Serialization ────────────────────────────────────────────────────────────


def serialize_snapshot(snapshot: AttackSurfaceSnapshot) -> str:
    """Serialize an AttackSurfaceSnapshot to a JSON string for client_memory.

    Args:
        snapshot: The snapshot to serialize.

    Returns:
        A JSON string safe for storage in the client_memory table.
    """
    return json.dumps(snapshot.to_dict(), separators=(",", ":"), sort_keys=True)


def deserialize_snapshot(data: str) -> AttackSurfaceSnapshot:
    """Deserialize a JSON string back into an AttackSurfaceSnapshot.

    Args:
        data: JSON string previously produced by serialize_snapshot.

    Returns:
        A reconstituted AttackSurfaceSnapshot.

    Raises:
        ValueError: If the data cannot be parsed or is missing required fields.
    """
    try:
        raw = json.loads(data)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"Invalid snapshot JSON: {exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError(f"Expected dict, got {type(raw).__name__}")

    return AttackSurfaceSnapshot(
        endpoints=set(raw.get("endpoints", [])),
        technologies=raw.get("technologies", {}),
        subdomains=set(raw.get("subdomains", [])),
        parameters={
            k: set(v) for k, v in raw.get("parameters", {}).items()
        },
        findings_count=raw.get("findings_count", 0),
        timestamp=raw.get("timestamp", ""),
    )


# ── Database Integration ─────────────────────────────────────────────────────


def load_previous_snapshot(
    db: Any,
    customer_id: str,
) -> Optional[AttackSurfaceSnapshot]:
    """Load the most recent attack surface snapshot from client_memory.

    Uses raw SQL to avoid ORM mapper conflicts (orchestrator must not
    import API models).

    Args:
        db: SQLAlchemy Session.
        customer_id: The customer/project identifier.

    Returns:
        The deserialized snapshot, or None if no previous snapshot exists.
    """
    if not DIFFERENTIAL_ANALYSIS_ENABLED:
        return None

    try:
        from sqlalchemy import text as sa_text

        result = db.execute(
            sa_text(
                "SELECT value FROM client_memory "
                "WHERE customer_id = :cid AND key = :key "
                "ORDER BY updated_at DESC LIMIT 1"
            ),
            {"cid": customer_id, "key": SNAPSHOT_MEMORY_KEY},
        ).fetchone()

        if not result:
            logger.info(
                "No previous attack surface snapshot for customer %s",
                customer_id,
            )
            return None

        snapshot = deserialize_snapshot(result[0])
        logger.info(
            "Loaded previous snapshot for customer %s: %d endpoints, "
            "%d subdomains, captured at %s",
            customer_id,
            len(snapshot.endpoints),
            len(snapshot.subdomains),
            snapshot.timestamp,
        )
        return snapshot

    except Exception:
        logger.exception(
            "Failed to load previous snapshot for customer %s", customer_id
        )
        return None


def save_current_snapshot(
    db: Any,
    customer_id: str,
    snapshot: AttackSurfaceSnapshot,
) -> bool:
    """Save the current attack surface snapshot to client_memory.

    Called at run finalization so the next run has a baseline to diff against.
    Uses UPSERT semantics (INSERT ... ON CONFLICT UPDATE).

    Args:
        db: SQLAlchemy Session.
        customer_id: The customer/project identifier.
        snapshot: The snapshot to persist.

    Returns:
        True if saved successfully, False otherwise.
    """
    if not DIFFERENTIAL_ANALYSIS_ENABLED:
        return False

    # Stamp the snapshot with the current time
    if not snapshot.timestamp:
        snapshot.timestamp = datetime.now(timezone.utc).isoformat()

    serialized = serialize_snapshot(snapshot)

    try:
        from sqlalchemy import text as sa_text

        db.execute(
            sa_text(
                "INSERT INTO client_memory (customer_id, key, value, updated_at) "
                "VALUES (:cid, :key, :val, NOW()) "
                "ON CONFLICT (customer_id, key) "
                "DO UPDATE SET value = :val, updated_at = NOW()"
            ),
            {
                "cid": customer_id,
                "key": SNAPSHOT_MEMORY_KEY,
                "val": serialized,
            },
        )
        db.commit()
        logger.info(
            "Saved attack surface snapshot for customer %s: %d endpoints, "
            "%d subdomains",
            customer_id,
            len(snapshot.endpoints),
            len(snapshot.subdomains),
        )
        return True

    except Exception:
        logger.exception(
            "Failed to save snapshot for customer %s", customer_id
        )
        try:
            db.rollback()
        except Exception:
            pass
        return False
