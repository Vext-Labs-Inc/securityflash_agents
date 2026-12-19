"""
Entrypoint for validator agent.

Starts the ValidatorAgent and runs forever.
"""
import asyncio
import logging
import os
import sys
from uuid import uuid4

from aiohttp import web

# Setup logging
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


async def _playwright_preflight():
    """Pre-flight check: verify Playwright Chromium is available for browser verification."""
    try:
        from playwright.async_api import async_playwright
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            await browser.close()
        logger.info("Playwright pre-flight OK — browser verification enabled")
        return True
    except Exception as e:
        logger.warning("Playwright pre-flight FAILED: %s — browser verification will be skipped", e)
        return False


async def main():
    """Main entry point for validator agent."""
    logger.info("Starting Validator Agent...")

    # Playwright pre-flight check
    await _playwright_preflight()

    # Initialize LLM provider
    from apps.llm.provider_factory import LLMProviderFactory
    llm = LLMProviderFactory.create()

    # Initialize database session
    db = _create_db_session()

    # Create and run the validator
    from apps.validator_agent.validator import ValidatorAgent

    validator = ValidatorAgent(
        llm_provider=llm,
        db_session=db,
        validator_id=f"validator-{uuid4().hex[:8]}"
    )

    # Run forever
    await validator.run_forever()


def _create_db_session():
    """Create database session."""
    try:
        from apps.api.db.session import SessionLocal
        return SessionLocal()
    except Exception as e:
        logger.warning(f"Could not create DB session: {e}")
        return None


# Health check endpoints
async def health_live(request):
    """Liveness probe."""
    return web.Response(text="OK")

async def health_ready(request):
    """Readiness probe."""
    return web.Response(text="OK")

async def start_health_server():
    """Start health check HTTP server."""
    app = web.Application()
    app.router.add_get("/health/live", health_live)
    app.router.add_get("/health/ready", health_ready)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", 8080)
    await site.start()
    logger.info("Health server started on port 8080")


if __name__ == "__main__":
    async def run():
        await start_health_server()
        await main()

    asyncio.run(run())
