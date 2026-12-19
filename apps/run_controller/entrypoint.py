"""Run Controller entrypoint — manages the complete lifecycle of a single run.

Launched as a K8s Job by the dispatcher. Env vars:
  RUN_ID  — required, the run to control
"""
import asyncio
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

    logger.info("[%s] Run controller starting", run_id[:8])

    from apps.run_controller.controller import RunController

    controller = RunController(run_id)

    # SIGTERM handler: K8s sends this on activeDeadlineSeconds or pod eviction
    def _handle_sigterm(signum, frame):
        logger.info("[%s] SIGTERM received — requesting shutdown", run_id[:8])
        controller.request_shutdown()

    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        await controller.run()
    except Exception as e:
        logger.error("[%s] Run controller failed: %s", run_id[:8], e, exc_info=True)
        controller.fail_run(str(e))
    finally:
        logger.info("[%s] Run controller cleanup", run_id[:8])
        controller.cleanup()

    logger.info("[%s] Run controller exiting", run_id[:8])


if __name__ == "__main__":
    asyncio.run(main())
