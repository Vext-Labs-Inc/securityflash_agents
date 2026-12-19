"""Specialist Coordinator entrypoint — K8s Job entrypoint for coordinator pods.

Launched as a K8s Job by the RunController when signal clustering detects
a domain that needs deep-dive investigation.

Env vars (required):
    RUN_ID                      — the run to coordinate for
    COORDINATOR_DOMAIN          — specialist domain (injection/auth/api/supply_chain/infra)
    COORDINATOR_SIGNALS         — JSON-encoded list of signal dicts

Env vars (optional):
    COORDINATOR_TIMEOUT_MIN     — timeout in minutes (default 30)
"""
import asyncio
import json
import logging
import os
import signal
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


async def main() -> None:
    run_id = os.environ.get("RUN_ID")
    if not run_id:
        logger.error("RUN_ID env var is required")
        sys.exit(1)

    domain = os.environ.get("COORDINATOR_DOMAIN")
    if not domain:
        logger.error("[%s] COORDINATOR_DOMAIN env var is required", run_id[:8])
        sys.exit(1)

    signals_raw = os.environ.get("COORDINATOR_SIGNALS", "[]")
    try:
        signals = json.loads(signals_raw)
    except json.JSONDecodeError as e:
        logger.error("[%s] Invalid COORDINATOR_SIGNALS JSON: %s", run_id[:8], e)
        sys.exit(1)

    timeout_min = int(os.environ.get("COORDINATOR_TIMEOUT_MIN", "30"))

    logger.info(
        "[%s] Specialist coordinator starting: domain=%s, signals=%d, timeout=%dm",
        run_id[:8], domain, len(signals), timeout_min,
    )

    from apps.run_controller.specialist_coordinator import SpecialistCoordinator

    coordinator = SpecialistCoordinator(
        run_id=run_id,
        domain=domain,
        signals=signals,
        timeout_min=timeout_min,
    )

    # SIGTERM handler: K8s sends this on activeDeadlineSeconds or pod eviction
    def _handle_sigterm(signum, frame):
        logger.info("[%s][%s] SIGTERM received — requesting shutdown", run_id[:8], domain)
        coordinator.request_shutdown()

    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        result = await coordinator.run()
        logger.info(
            "[%s][%s] Coordinator completed: %d/%d tested, %d confirmed",
            run_id[:8], domain,
            result.hypotheses_tested, result.hypotheses_total,
            result.findings_confirmed,
        )
    except Exception as e:
        logger.error("[%s][%s] Coordinator failed: %s", run_id[:8], domain, e, exc_info=True)

        # Publish error summary to Redis so RunController knows we failed
        try:
            redis_url = os.getenv("REDIS_URL", "")
            if redis_url:
                import redis
                r = redis.Redis.from_url(redis_url, decode_responses=False)
                error_data = json.dumps({
                    "domain": domain,
                    "run_id": run_id,
                    "error": str(e),
                    "hypotheses_total": 0,
                    "hypotheses_tested": 0,
                    "findings_confirmed": 0,
                    "findings_false_positive": 0,
                    "elapsed_sec": 0,
                })
                r.xadd(
                    f"specialist_result:{run_id}:{domain}",
                    {"data": error_data},
                    maxlen=10,
                )
        except Exception as redis_err:
            logger.warning("[%s][%s] Failed to publish error to Redis: %s",
                           run_id[:8], domain, redis_err)
    finally:
        logger.info("[%s][%s] Coordinator cleanup", run_id[:8], domain)
        coordinator.cleanup()

    logger.info("[%s][%s] Coordinator entrypoint exiting", run_id[:8], domain)


if __name__ == "__main__":
    asyncio.run(main())
