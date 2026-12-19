"""Entrypoint for agentic orchestrator service."""
import logging
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

logger = logging.getLogger(__name__)

from apps.agentic_orchestrator.swarm_manager import SwarmManager


def start_health_server(port: int) -> ThreadingHTTPServer:
    """Start a lightweight health server for probes."""

    class HealthHandler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path in ("/health", "/health/live", "/health/ready"):
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(b"OK")
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):  # noqa: A003
            return

    server = ThreadingHTTPServer(("0.0.0.0", port), HealthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    logger.info("Orchestrator health server listening on port %s", port)
    return server


def _is_production_env() -> bool:
    env = os.getenv("ENV", "").strip().lower()
    environment = os.getenv("ENVIRONMENT", "").strip().lower()
    return env in {"prod", "production"} or environment in {"prod", "production"}


def main() -> None:
    logger.info("Starting agentic orchestrator runner...")
    port = int(os.getenv("ORCHESTRATOR_HEALTH_PORT", "8080"))
    start_health_server(port)

    # Canonical runtime: SwarmManager only.
    # Legacy orchestrator is explicitly disabled and cannot be selected implicitly.
    legacy_requested = os.getenv("LEGACY_ORCHESTRATOR_ENABLED", "false").lower() in ("true", "1", "yes")
    if legacy_requested:
        if _is_production_env():
            raise RuntimeError(
                "LEGACY_ORCHESTRATOR_ENABLED=true is forbidden in production. "
                "Canonical SwarmManager runtime is mandatory."
            )
        raise RuntimeError(
            "LEGACY_ORCHESTRATOR_ENABLED=true is not supported. "
            "Set LEGACY_ORCHESTRATOR_ENABLED=false and use SwarmManager."
        )

    swarm_mode = os.getenv("SWARM_MODE", "").strip().lower()
    if swarm_mode and swarm_mode not in ("true", "1", "yes"):
        logger.warning(
            "SWARM_MODE=%s ignored. Runtime is fixed to SwarmManager.", swarm_mode
        )

    if _is_production_env():
        require_action_auth = os.getenv("AGENT_REQUIRE_ACTION_AUTH", "true").strip().lower() in ("true", "1", "yes")
        if not require_action_auth:
            raise RuntimeError(
                "AGENT_REQUIRE_ACTION_AUTH must be true in production."
            )
        agent_mode = os.getenv("AGENT_MODE", "pipeline").strip().lower()
        if agent_mode != "pipeline":
            raise RuntimeError(
                "AGENT_MODE must be 'pipeline' in production. "
                "Canonical 6-stage runtime is mandatory."
            )

    # v66: Dispatcher mode — thin dispatcher spawns per-run controller pods
    dispatcher_mode = os.getenv("DISPATCHER_MODE", "false").lower() in ("true", "1", "yes")
    if dispatcher_mode:
        from apps.agentic_orchestrator.dispatcher import RunDispatcher
        logger.info("Starting RunDispatcher (v66 per-run controller architecture)")

        # v88: Zero-Day Hunter Dispatcher — continuous 0day hunting daemon
        zd_enabled = os.getenv("ZERODAY_HUNTER_ENABLED", "false").lower() in ("true", "1")
        if zd_enabled:
            from apps.agentic_orchestrator.zeroday_dispatcher import ZeroDayDispatcher
            zd_dispatcher = ZeroDayDispatcher()
            zd_thread = threading.Thread(target=zd_dispatcher.run_forever, daemon=True)
            zd_thread.start()
            logger.info("ZeroDayDispatcher started in background thread (%d hunters)",
                        zd_dispatcher.max_hunters)

        dispatcher = RunDispatcher(
            poll_interval_sec=float(os.getenv("POLL_INTERVAL_SEC", "5")),
            max_concurrent_runs=int(os.getenv("MAX_CONCURRENT_RUNS", "3")),
            namespace=os.getenv("RUNS_NAMESPACE", "vext-runs"),
        )
        dispatcher.run_forever()
        return

    logger.info("Starting canonical SwarmManager runtime")
    max_tools = int(os.getenv("MAX_CONCURRENT_TOOLS", "15"))
    max_browsers = int(os.getenv("MAX_CONCURRENT_BROWSERS", "10"))
    max_validators = int(os.getenv("MAX_CONCURRENT_VALIDATORS", "10"))
    selector = os.getenv("ORCHESTRATOR_RUN_PROFILE_SELECTOR", "ALL").strip().upper() or "ALL"
    stack_kind = os.getenv("ORCHESTRATOR_STACK_KIND", "").strip().lower()
    if selector == "CTF_HUNTER" or stack_kind == "ctf_hunter":
        if _is_production_env():
            raise RuntimeError(
                "Dedicated CTF runtime selection is forbidden in production. "
                "Use canonical SwarmManager with engagement_intent=CTF_FLAG."
            )
        if os.getenv("ALLOW_LEGACY_CTF_SELECTOR_NON_PROD", "false").lower() not in ("true", "1", "yes"):
            raise RuntimeError(
                "Dedicated CTF runtime selector is disabled. "
                "If you need compatibility in non-prod, set ALLOW_LEGACY_CTF_SELECTOR_NON_PROD=true."
            )
        logger.warning(
            "Legacy CTF selector requested in non-prod; canonical SwarmManager will still run."
        )

    orchestrator = SwarmManager(
        poll_interval_sec=float(os.getenv("POLL_INTERVAL_SEC", "2")),
        max_concurrent_tools=max_tools,
        max_concurrent_browsers=max_browsers,
        max_concurrent_validators=max_validators,
        runs_namespace=os.getenv("RUNS_NAMESPACE", "vext-runs"),
        agent_image=os.getenv("AGENT_IMAGE"),
        operator_image=os.getenv("OPERATOR_IMAGE"),
        validator_image=os.getenv("VALIDATOR_IMAGE"),
    )
    logger.info(
        "Swarm manager: %d tools, %d browsers, %d validators (selector=%s)",
        max_tools,
        max_browsers,
        max_validators,
        selector,
    )

    logger.info("Entering run_forever loop...")
    orchestrator.run_forever()


if __name__ == "__main__":
    main()
