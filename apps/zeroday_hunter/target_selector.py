"""Target selection and rotation for zero-day hunters.

Selects which project to hunt based on:
- Time since last hunted (longer ago = higher priority)
- Number of discovered endpoints (more surface = more opportunities)
- Historical finding rate (more findings = more fertile)
- Technology diversity (more frameworks = more pattern transfer)

Each hunter gets assigned one target at a time via Redis.
Targets rotate every ZERODAY_TARGET_ROTATION_MIN (default 120 min).
"""
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def get_assigned_target(redis_client, hunter_id: str) -> Optional[Dict[str, Any]]:
    """Claim a target from the pool written by the dispatcher.

    Uses LPOP on `zd:target_pool` (list of JSON targets). After claiming,
    writes `zd:target:{hunter_id}` for tracking. Returns None if pool is empty.
    """
    # First check if we already have an assignment
    existing = redis_client.get(f"zd:target:{hunter_id}")
    if existing:
        try:
            data = existing.decode() if isinstance(existing, bytes) else existing
            return json.loads(data)
        except Exception:
            pass

    # Pop from shared target pool
    raw = redis_client.lpop("zd:target_pool")
    if not raw:
        return None
    try:
        data = raw.decode() if isinstance(raw, bytes) else raw
        target = json.loads(data)
        # Write our own assignment for tracking (TTL = 3 hours)
        redis_client.set(f"zd:target:{hunter_id}", json.dumps(target), ex=10800)
        logger.info("Claimed target from pool: %s (%s)", target.get("project_name", "?"), target.get("target_url", "?"))
        return target
    except Exception as e:
        logger.warning("Failed to parse target from pool: %s", e)
        return None


def select_targets_for_hunters(
    db_session,
    redis_client,
    max_hunters: int = 4,
    rotation_min: int = 120,
) -> List[Dict[str, Any]]:
    """Select targets and write assignments to Redis.

    Called by ZeroDayDispatcher in the orchestrator.
    Returns list of assigned targets.
    """
    from sqlalchemy import text as sa_text

    try:
        rows = db_session.execute(sa_text("""
            SELECT p.id, p.name, p.target_url, p.customer_id,
                   MAX(COALESCE(CAST(r.scope AS TEXT), '{}')) as scope,
                   COUNT(DISTINCT r.id) as run_count,
                   COUNT(DISTINCT f.id) as finding_count,
                   MAX(zh.ended_at) as last_hunted
            FROM projects p
            JOIN runs r ON r.project_id = p.id AND CAST(r.status AS TEXT) = 'COMPLETED'
            LEFT JOIN findings f ON f.run_id = r.id
                AND CAST(f.severity AS TEXT) IN ('CRITICAL', 'HIGH', 'MEDIUM')
            LEFT JOIN zeroday_hunts zh ON zh.project_id = p.id
            WHERE p.target_url IS NOT NULL
              AND p.target_url != ''
              AND LOWER(COALESCE(p.name, '')) NOT LIKE '%ctf%'
              AND LOWER(COALESCE(p.name, '')) NOT LIKE '%training%'
              AND LOWER(COALESCE(p.name, '')) NOT LIKE '%xbow%'
              AND LOWER(COALESCE(p.name, '')) NOT LIKE '%xben%'
              AND p.target_url NOT LIKE '%svc.cluster.local%'
              AND p.target_url NOT LIKE 'http://10.%'
              AND p.target_url NOT LIKE 'http://172.%'
              AND p.target_url NOT LIKE 'http://192.168.%'
            GROUP BY p.id
            HAVING COUNT(DISTINCT r.id) >= 1
            ORDER BY MAX(zh.ended_at) ASC NULLS FIRST, COUNT(DISTINCT f.id) DESC
            LIMIT :limit
        """), {"limit": max_hunters * 3}).fetchall()
    except Exception as e:
        logger.warning("Failed to query targets: %s", e)
        return []

    if not rows:
        logger.info("No eligible targets for zero-day hunting")
        return []

    # Source-code repos are not live services — DAST hypothesis testing against
    # github.com, gitlab.com, raw.githubusercontent.com, etc. will never find
    # exploitable web vulns and only produces LLM hallucinations.
    _REPO_HOSTS = (
        "github.com", "gitlab.com", "raw.githubusercontent.com",
        "bitbucket.org", "sourcegraph.com", "gitea.io",
    )

    # Build target list (up to max_hunters unique projects)
    assignments = []
    used_projects = set()

    for row in rows:
        if len(assignments) >= max_hunters:
            break
        project_id = str(row[0])
        if project_id in used_projects:
            continue

        target_url = row[2] or ""
        # Skip code repository URLs — not live web services
        from urllib.parse import urlparse as _urlparse
        _host = _urlparse(target_url).hostname or ""
        if any(_host == h or _host.endswith("." + h) for h in _REPO_HOSTS):
            logger.info("Skipping repo URL (not a live service): %s", target_url)
            used_projects.add(project_id)
            continue

        scope = {}
        try:
            scope_raw = row[4]
            if isinstance(scope_raw, str):
                scope = json.loads(scope_raw)
            elif isinstance(scope_raw, dict):
                scope = scope_raw
        except Exception:
            pass

        target = {
            "project_id": project_id,
            "project_name": row[1] or "",
            "target_url": target_url,
            "customer_id": str(row[3]) if row[3] else "",
            "scope": scope,
            "run_count": row[5],
            "finding_count": row[6],
            "last_hunted": str(row[7]) if row[7] else None,
        }
        used_projects.add(project_id)
        assignments.append(target)

    # Write to shared target pool (RPUSH so hunters LPOP in order)
    if assignments:
        ttl = rotation_min * 60 + 300
        pipe = redis_client.pipeline()
        pipe.delete("zd:target_pool")
        for t in assignments:
            pipe.rpush("zd:target_pool", json.dumps(t))
        pipe.expire("zd:target_pool", ttl)
        pipe.execute()
        for t in assignments:
            logger.info("Queued target: %s (%s)", t["project_name"], t["target_url"])

    return assignments


def release_target(redis_client, hunter_id: str) -> None:
    """Release the target assignment when rotating to a new target."""
    redis_client.delete(f"zd:target:{hunter_id}")
    # Extract index from hunter_id
    try:
        idx = hunter_id.split("-")[-1]
        redis_client.delete(f"zd:hunting:lock:{idx}")
    except Exception:
        pass
