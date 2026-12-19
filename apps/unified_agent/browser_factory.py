"""Browser factory — creates Camoufox (external) or Playwright Chromium (internal).

Dual-browser architecture:
- External targets (bug bounty): Camoufox Firefox with real JA4+ TLS fingerprint,
  mitmproxy sidecar for traffic capture, and behavioral simulation.
- Internal targets (CTF/K8s): Playwright Chromium with JS-based stealth (fast, no overhead).

Both return Playwright-compatible Page objects, so the BrowserAgentLoop
action execution code works unchanged.
"""
import asyncio
import logging
import os
from typing import Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

# Feature flag: "auto" = Camoufox for external, Chromium for internal
# Set to "chromium" to disable Camoufox entirely
BROWSER_ENGINE = os.getenv("BROWSER_ENGINE", "auto")

# mitmproxy sidecar proxy (localhost) — replaces BrightData residential proxy
MITMPROXY_SIDECAR_ENABLED = os.getenv("MITMPROXY_SIDECAR_ENABLED", "").lower() == "true"
MITMPROXY_PROXY_URL = "http://127.0.0.1:8080" if MITMPROXY_SIDECAR_ENABLED else ""


class BrowserSession:
    """Wraps either a Camoufox or Playwright browser session.

    Provides unified interface: .page, .context, .browser, .engine, .close().
    """

    def __init__(self, browser, context, page, engine: str, cleanup_cbs=None):
        self.browser = browser
        self.context = context
        self.page = page
        self.engine = engine  # "camoufox" | "chromium"
        self._cleanup_cbs = cleanup_cbs or []

    async def close(self):
        """Close browser resources with timeouts to prevent hanging."""
        if self.context:
            try:
                await asyncio.wait_for(self.context.close(), timeout=5.0)
            except Exception:
                pass
        try:
            await asyncio.wait_for(self.browser.close(), timeout=5.0)
        except Exception:
            pass
        for cb in self._cleanup_cbs:
            try:
                await cb()
            except Exception:
                pass


def _camoufox_available() -> bool:
    """Check if camoufox package is installed."""
    try:
        import camoufox  # noqa: F401
        return True
    except ImportError:
        return False


def parse_proxy_url(proxy_url: str) -> dict:
    """Parse proxy URL into Playwright/Camoufox-compatible format.

    Input:  http://host:port
    Output: {"server": "http://host:port"}
    """
    parsed = urlparse(proxy_url)
    server = f"{parsed.scheme}://{parsed.hostname}"
    if parsed.port:
        server += f":{parsed.port}"
    config = {"server": server}
    if parsed.username:
        config["username"] = parsed.username
    if parsed.password:
        config["password"] = parsed.password
    return config


async def create_browser(
    start_url: str,
    is_internal: bool,
    proxy_url: Optional[str] = None,
) -> BrowserSession:
    """Create the appropriate browser for the target.

    - Internal targets (K8s CTFs): Playwright Chromium, no proxy, fast
    - External targets: Camoufox Firefox + residential proxy + behavioral sim
    """
    # Skip Camoufox for CTF targets — Chromium is faster and avoids download/TLS issues
    _is_ctf_target = os.getenv("AGENT_CTF_TARGET", "").lower() in ("true", "1", "yes")
    use_camoufox = (
        not is_internal
        and not _is_ctf_target
        and BROWSER_ENGINE in ("auto", "camoufox")
        and _camoufox_available()
    )

    if use_camoufox:
        try:
            return await _create_camoufox_session(proxy_url)
        except Exception as exc:
            logger.warning("Camoufox with proxy failed (%s): %s — retrying without proxy", type(exc).__name__, exc)
            try:
                return await _create_camoufox_session(proxy_url=None, skip_default_proxy=True)
            except Exception as exc2:
                logger.error("Camoufox without proxy also failed, falling back to Chromium: %s", exc2)
                return await _create_chromium_session(is_internal=False, proxy_url=None)
    else:
        if not is_internal and not _camoufox_available():
            logger.warning("Camoufox not installed — using Playwright Chromium for external target")
        return await _create_chromium_session(is_internal, proxy_url)


async def _create_camoufox_session(
    proxy_url: Optional[str] = None,
    skip_default_proxy: bool = False,
) -> BrowserSession:
    """Launch Camoufox Firefox with anti-detection."""
    from camoufox.async_api import AsyncCamoufox
    from apps.unified_agent.browser_stealth import get_camoufox_options

    # Ensure Xauthority exists for Xvfb virtual display
    xauth = os.environ.get("XAUTHORITY", os.path.expanduser("~/.Xauthority"))
    if not os.path.exists(xauth):
        try:
            open(xauth, "a").close()
            os.environ["XAUTHORITY"] = xauth
        except OSError:
            os.environ["XAUTHORITY"] = "/tmp/.Xauthority"
            open("/tmp/.Xauthority", "a").close()

    # Build proxy config — use mitmproxy sidecar (localhost:8080) or explicit proxy_url
    proxy_config = None
    effective_proxy = proxy_url or (MITMPROXY_PROXY_URL if not skip_default_proxy else "")
    if effective_proxy:
        proxy_config = parse_proxy_url(effective_proxy)
        logger.info("Camoufox using proxy: %s", proxy_config.get("server", ""))

    opts = get_camoufox_options(proxy_config=proxy_config)

    # AsyncCamoufox is an async context manager — we enter it manually
    # and store the exit callback for cleanup
    cm = AsyncCamoufox(**opts)
    browser = await cm.__aenter__()

    # When using mitmproxy, the proxy re-signs TLS certs with its own CA.
    # Firefox rejects these with SEC_ERROR_UNKNOWN_ISSUER unless we tell
    # Playwright to ignore HTTPS errors.
    if effective_proxy:
        context = await browser.new_context(ignore_https_errors=True)
        page = await context.new_page()
        logger.info("Camoufox: ignore_https_errors=True (proxy active)")
    else:
        context = None
        page = await browser.new_page()

    async def camoufox_cleanup():
        try:
            await cm.__aexit__(None, None, None)
        except Exception:
            pass

    logger.info(
        "Camoufox Firefox launched (headless=virtual, humanize=True, proxy=%s)",
        bool(effective_proxy),
    )
    return BrowserSession(
        browser=browser,
        context=context,
        page=page,
        engine="camoufox",
        cleanup_cbs=[camoufox_cleanup],
    )


async def _create_chromium_session(
    is_internal: bool,
    proxy_url: Optional[str],
) -> BrowserSession:
    """Launch Playwright Chromium with JS-based stealth (fallback path).
    """
    from playwright.async_api import async_playwright
    from apps.unified_agent.browser_stealth import (
        apply_stealth,
        get_stealth_context_options,
    )

    pw_instance = await async_playwright().start()

    chrome_args = [
        "--disable-blink-features=AutomationControlled",
        "--disable-dev-shm-usage",
        "--no-sandbox",
    ]
    if is_internal:
        chrome_args.append("--no-proxy-server")
        logger.info("Internal target — Chromium with --no-proxy-server")

    browser = await pw_instance.chromium.launch(headless=True, args=chrome_args)

    proxy_config = None
    if proxy_url and not is_internal:
        proxy_config = parse_proxy_url(proxy_url)
        logger.info("Chromium using proxy: %s", proxy_config.get("server", ""))

    stealth_opts = get_stealth_context_options(proxy_config=proxy_config)
    stealth_opts["extra_http_headers"]["ngrok-skip-browser-warning"] = "true"
    # Accept proxy TLS certs: mitmproxy re-signs with its own CA
    if MITMPROXY_SIDECAR_ENABLED:
        stealth_opts["ignore_https_errors"] = True
    context = await browser.new_context(**stealth_opts)
    await apply_stealth(context)
    page = await context.new_page()

    async def pw_cleanup():
        await pw_instance.stop()

    logger.info("Playwright Chromium launched (internal=%s)", is_internal)
    return BrowserSession(
        browser=browser,
        context=context,
        page=page,
        engine="chromium",
        cleanup_cbs=[pw_cleanup],
    )
