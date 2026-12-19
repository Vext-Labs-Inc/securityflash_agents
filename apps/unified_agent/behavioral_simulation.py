"""Behavioral simulation layer — human-like mouse, typing, and scrolling.

Uses emunium for Bezier curve mouse paths, natural keystroke cadence,
and smooth scrolling to bypass behavioral bot detection.

Only used for external targets (Camoufox path). Internal CTF targets
skip this for speed.

Falls back gracefully to standard Playwright calls if emunium is not installed.
"""
import logging
import random
from typing import Optional

logger = logging.getLogger(__name__)

_emunium_available: Optional[bool] = None


def is_emunium_available() -> bool:
    """Check if emunium package is installed (cached)."""
    global _emunium_available
    if _emunium_available is None:
        try:
            from emunium import EmuniumPlaywright  # noqa: F401
            _emunium_available = True
        except (ImportError, SystemExit, Exception):
            _emunium_available = False
            logger.warning("emunium not available — behavioral simulation disabled")
    return _emunium_available


class BehavioralSimulator:
    """Wraps emunium for human-like page interactions.

    If emunium is not available, all methods fall back to standard Playwright calls.
    """

    def __init__(self, page):
        self.page = page
        self._emunium = None
        if is_emunium_available():
            from emunium import EmuniumPlaywright
            self._emunium = EmuniumPlaywright(page)
            logger.info("Behavioral simulator initialized (emunium Bezier curves active)")

    @property
    def active(self) -> bool:
        return self._emunium is not None

    async def human_click(self, selector: str, timeout_ms: int = 10000) -> None:
        """Click with Bezier curve mouse movement to element."""
        if self._emunium:
            try:
                element = self.page.locator(selector).first
                await self._emunium.click_at(element)
                return
            except Exception as exc:
                logger.debug("Emunium click failed on '%s', falling back: %s", selector, exc)
        # Fallback to standard click
        await self.page.click(selector, timeout=timeout_ms)

    async def human_type(self, selector: str, text: str, timeout_ms: int = 10000) -> None:
        """Type with natural keystroke cadence (~280 characters per minute)."""
        if self._emunium:
            try:
                element = self.page.locator(selector).first
                await self._emunium.type_at(element, text, characters_per_minute=280)
                return
            except Exception as exc:
                logger.debug("Emunium type failed on '%s', falling back: %s", selector, exc)
        await self.page.fill(selector, text, timeout=timeout_ms)

    async def human_scroll(self, direction: str = "down", amount: int = 500) -> None:
        """Smooth scroll in small increments with random delays."""
        steps = random.randint(3, 6)
        per_step = amount // steps
        for _ in range(steps):
            delta = per_step + random.randint(-20, 20)
            if direction == "down":
                await self.page.evaluate(f"window.scrollBy(0, {delta})")
            else:
                await self.page.evaluate(f"window.scrollBy(0, -{delta})")
            await self.page.wait_for_timeout(random.randint(50, 150))

    async def human_form_fill(self, fields: dict, submit_selector: Optional[str] = None) -> None:
        """Fill form fields with human-like typing, then submit."""
        for selector, value in fields.items():
            await self.human_type(selector, value)
            # Small pause between fields
            await self.page.wait_for_timeout(random.randint(200, 600))

        if submit_selector:
            await self.human_click(submit_selector)
