"""Continuous Zero-Day Hunter Entrypoint.

Runs as a persistent K8s Deployment (not ephemeral Job).
Loop: get assigned target → hunt → persist results → rotate → repeat.

Usage: python -m apps.zeroday_hunter.entrypoint
Env vars:
  HUNTER_ID                    - Unique hunter identifier (auto-generated if not set)
  REDIS_URL                    - Redis for target assignments and pattern library
  CONTROL_PLANE_INTERNAL_URL   - API base URL for findings persistence
  INTERNAL_SERVICE_TOKEN       - Auth token for internal API calls
  VEXT_LLM_PROVIDER            - Should be "bedrock" (Opus only)
  BEDROCK_MODEL_ID             - Should be "us.anthropic.claude-opus-4-6-v1"
  ZERODAY_TARGET_ROTATION_MIN  - Minutes per target (default: 120)
  DATABASE_URL                 - DB connection for hunt persistence
"""
import asyncio
import logging
import os
import sys
import time
from pathlib import Path
from uuid import uuid4

import httpx

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("zeroday_hunter")

# Liveness probe file — K8s checks this to know the hunter is alive
HEARTBEAT_FILE = Path("/tmp/hunter_alive")


def _write_heartbeat():
    """Update heartbeat file for K8s liveness probe."""
    try:
        HEARTBEAT_FILE.write_text(str(time.time()))
    except Exception:
        pass


async def _send_slack_notification(summary: dict) -> None:
    """Send Slack notification ONLY for findings that passed the bounty gate."""
    webhook_url = os.getenv("SLACK_WEBHOOK_URL")
    if not webhook_url:
        return

    # Only notify on findings that actually passed the bounty gate and were persisted
    accepted_findings = summary.get("bounty_gate_accepted", [])
    if not accepted_findings:
        return  # Confirmed hypotheses that were rejected = noise, skip entirely

    target = summary.get("target_url", "?")
    mode = summary.get("hunting_mode", "?")
    duration = summary.get("duration_min", 0)
    hunter = summary.get("hunter_id", "?")
    program = summary.get("program_name") or target

    # Build clean text fallback (shown in mobile notifications)
    fallback_lines = [f":rotating_light: {len(accepted_findings)} validated finding(s) on {program}"]
    for f in accepted_findings[:3]:
        sev = f.get("severity", "?").upper()
        fallback_lines.append(f"• [{sev}] {f.get('title', 'Untitled')} — {f.get('affected_target', target)}")
    fallback_text = "\n".join(fallback_lines)

    blocks = [
        {
            "type": "header",
            "text": {
                "type": "plain_text",
                "text": f":rotating_light: {len(accepted_findings)} Finding(s) — {program}",
                "emoji": True,
            },
        },
    ]

    for f in accepted_findings[:3]:  # cap at 3 per message
        sev = f.get("severity", "UNKNOWN").upper()
        sev_emoji = {
            "CRITICAL": ":red_circle:",
            "HIGH": ":orange_circle:",
            "MEDIUM": ":yellow_circle:",
            "LOW": ":white_circle:",
        }.get(sev, ":white_circle:")

        title = f.get("title", "Untitled")
        affected = f.get("affected_target") or f.get("file_path") or target
        vuln_type = f.get("vuln_type") or f.get("category") or "unknown"
        finding_id = f.get("id", "")

        # Show proof — strip metadata-preamble lines ("Target: X", "Mode: Y", etc.)
        raw_proof = (f.get("description") or "").strip()
        proof_lines = [
            ln for ln in raw_proof.splitlines()
            if not any(ln.strip().startswith(pfx) for pfx in
                       ("Target:", "Mode:", "Findings:", "Confirmed:", "Hunter ", "Duration:"))
        ]
        proof = " ".join(proof_lines).strip()[:200] or raw_proof[:200]

        blocks.append({
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"{sev_emoji} *[{sev}] {title}*\n"
                    f"*Type:* `{vuln_type}`  *Target:* `{affected}`\n"
                    f"*Proof:* {proof}"
                ),
            },
        })
        if finding_id:
            api_base = os.getenv("VEXT_PUBLIC_URL", "https://app.tryvext.com")
            blocks.append({
                "type": "actions",
                "elements": [{
                    "type": "button",
                    "text": {"type": "plain_text", "text": "View Finding"},
                    "url": f"{api_base}/findings/{finding_id}",
                    "style": "primary",
                }],
            })
        blocks.append({"type": "divider"})

    blocks.append({
        "type": "context",
        "elements": [{"type": "mrkdwn", "text": f"Hunter `{hunter}` | Mode: `{mode}` | Duration: {duration:.0f}min"}],
    })

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(webhook_url, json={"text": fallback_text, "blocks": blocks})
            if resp.status_code == 200:
                logger.info("Slack notification sent for %s (%d findings)", target, len(accepted_findings))
            else:
                logger.warning("Slack notification failed: %s", resp.status_code)
    except Exception as e:
        logger.warning("Slack notification error: %s", e)


async def main():
    """Continuous zero-day hunting loop."""
    hunter_id = os.getenv("HUNTER_ID", f"zd-hunter-{uuid4().hex[:6]}")
    redis_url = os.getenv("REDIS_URL", "")
    api_url = os.getenv(
        "CONTROL_PLANE_INTERNAL_URL",
        "http://vext-api.vext.svc.cluster.local:8000",
    )
    db_url = os.getenv("DATABASE_URL", "")
    rotation_min = int(os.getenv("ZERODAY_TARGET_ROTATION_MIN", "120"))

    logger.info(
        "=== ZERO-DAY HUNTER STARTING === id=%s rotation=%dmin",
        hunter_id, rotation_min,
    )

    # Initialize Redis connection
    import redis
    redis_client = redis.Redis.from_url(redis_url, decode_responses=False)
    logger.info("Redis connected: %s", redis_url.split("@")[-1] if "@" in redis_url else redis_url)

    # Initialize pattern library
    from apps.zeroday_hunter.pattern_library import PatternLibrary
    pattern_library = PatternLibrary(redis_client)

    # Initialize LLM provider (Opus 4.6 for zero-day hunting)
    os.environ.setdefault("VEXT_LLM_PROVIDER", "bedrock")
    os.environ.setdefault("BEDROCK_MODEL_ID", "us.anthropic.claude-opus-4-6-v1")
    os.environ.setdefault("BEDROCK_MAX_TOKENS", "8192")

    from apps.llm.provider_factory import LLMProviderFactory
    llm = LLMProviderFactory.create()
    logger.info(
        "LLM: %s (model=%s) — Opus 4.6 for deep reasoning",
        type(llm).__name__,
        os.getenv("BEDROCK_MODEL_ID", "unknown"),
    )

    # Initialize DB session (for hunt persistence)
    db_session = None
    if db_url:
        try:
            from sqlalchemy import create_engine
            from sqlalchemy.orm import sessionmaker
            engine = create_engine(db_url, pool_pre_ping=True, pool_size=2)
            Session = sessionmaker(bind=engine)
            db_session = Session()
            logger.info("DB connected for hunt persistence")
        except Exception as e:
            logger.warning("DB connection failed (hunts won't persist): %s", e)

    # Create hunter agent
    from apps.zeroday_hunter.hunter_agent import ZeroDayHunterAgent
    hunter = ZeroDayHunterAgent(
        hunter_id=hunter_id,
        redis_url=redis_url,
        api_base_url=api_url,
        llm_provider=llm,
        pattern_library=pattern_library,
    )

    # Hunting mode rotation
    from apps.zeroday_hunter.hunting_specializations import HUNTING_MODE_ROTATION
    mode_index = 0

    _write_heartbeat()
    logger.info("Hunter %s ready — entering continuous loop", hunter_id)

    # ---- Main continuous loop ----
    cycle_count = 0
    while True:
        _write_heartbeat()

        # 1. Get assigned target from Redis
        from apps.zeroday_hunter.target_selector import get_assigned_target
        target = get_assigned_target(redis_client, hunter_id)

        if not target:
            logger.info("No target assigned — waiting 30s for dispatcher to assign one")
            await asyncio.sleep(30)
            continue

        # 2. Select hunting mode (rotate through modes)
        hunting_mode = HUNTING_MODE_ROTATION[mode_index % len(HUNTING_MODE_ROTATION)]
        mode_index += 1
        cycle_count += 1

        logger.info(
            "=== CYCLE %d === target=%s mode=%s",
            cycle_count, target.get("target_url", "?"), hunting_mode,
        )

        # 3. Run hunt cycle
        try:
            summary = await hunter.hunt_cycle(target, hunting_mode)

            # 4. Persist hunt results to DB
            if db_session:
                await hunter.persist_hunt_to_db(summary, db_session)

            logger.info(
                "Cycle %d complete: %d hypotheses, %d confirmed, %d findings",
                cycle_count,
                summary.get("hypotheses_tested", 0),
                summary.get("hypotheses_confirmed", 0),
                summary.get("findings_submitted", 0),
            )

            # Send Slack alert on findings or confirmed hypotheses
            await _send_slack_notification(summary)
        except Exception as e:
            logger.error("Hunt cycle failed: %s", e, exc_info=True)

        # 5. Cool-down between cycles
        _write_heartbeat()
        cooldown_sec = 60
        logger.info("Cool-down %ds before next cycle", cooldown_sec)
        await asyncio.sleep(cooldown_sec)


if __name__ == "__main__":
    asyncio.run(main())
