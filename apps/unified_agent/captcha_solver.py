"""
CAPTCHA Solver — Automated solving via CapSolver API.

Detects and solves:
- Cloudflare Turnstile
- hCaptcha
- reCAPTCHA v2/v3

Integrated into browser_loop.py: after every page.goto(), check for challenge
pages and auto-solve them before continuing.

Env vars:
  CAPSOLVER_API_KEY — API key for capsolver.com
"""
import asyncio
import logging
import os
import re
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

CAPSOLVER_API_BASE = "https://api.capsolver.com"


class CaptchaSolver:
    """Detect and solve CAPTCHAs on browser pages via CapSolver."""

    def __init__(self):
        self.api_key = os.getenv("CAPSOLVER_API_KEY", "")
        self.enabled = bool(self.api_key)
        if not self.enabled:
            logger.info("CaptchaSolver disabled (no CAPSOLVER_API_KEY)")

    async def detect_challenge(self, page) -> Optional[str]:
        """Detect if the current page is a CAPTCHA challenge.

        Returns the challenge type or None:
          "cloudflare_turnstile", "hcaptcha", "recaptcha_v2", "recaptcha_v3", None
        """
        try:
            title = (await page.title() or "").lower()
            url = page.url.lower()

            # Cloudflare Turnstile / JS Challenge
            if "just a moment" in title or "attention required" in title:
                return "cloudflare_turnstile"

            # Check page content for challenge markers
            content = await page.content()
            content_lower = content.lower()

            # Cloudflare challenge form
            if "challenges.cloudflare.com" in content_lower or 'id="challenge-form"' in content_lower:
                return "cloudflare_turnstile"

            # hCaptcha
            if "hcaptcha.com" in content_lower or 'data-sitekey' in content and 'hcaptcha' in content_lower:
                return "hcaptcha"

            # reCAPTCHA
            if "google.com/recaptcha" in content_lower or 'class="g-recaptcha"' in content_lower:
                # Distinguish v2 vs v3
                if 'recaptcha/api.js?render=' in content_lower:
                    return "recaptcha_v3"
                return "recaptcha_v2"

        except Exception as e:
            logger.debug("Challenge detection error: %s", e)

        return None

    async def handle_challenge(self, page) -> bool:
        """Detect and solve any CAPTCHA on the current page.

        Returns True if a CAPTCHA was solved (or no CAPTCHA present), False on failure.
        """
        if not self.enabled:
            return False

        challenge_type = await self.detect_challenge(page)
        if not challenge_type:
            return True  # No challenge

        logger.info("CAPTCHA detected: %s on %s", challenge_type, page.url)

        sitekey = await self._extract_sitekey(page, challenge_type)
        if not sitekey:
            logger.warning("Could not extract sitekey for %s on %s", challenge_type, page.url)
            return False

        token = await self._solve(challenge_type, sitekey, page.url)
        if not token:
            logger.warning("CAPTCHA solve failed for %s on %s", challenge_type, page.url)
            return False

        injected = await self._inject_token(page, challenge_type, token)
        if injected:
            logger.info("CAPTCHA solved: %s on %s", challenge_type, page.url)
            # Wait for page to process the solution
            await asyncio.sleep(3)
        return injected

    async def _extract_sitekey(self, page, challenge_type: str) -> Optional[str]:
        """Extract the sitekey from the page for the given challenge type."""
        try:
            content = await page.content()

            if challenge_type == "cloudflare_turnstile":
                # data-sitekey on turnstile widget
                match = re.search(r'data-sitekey=["\']([^"\']+)', content)
                if match:
                    return match.group(1)
                # Fallback: check script src for sitekey param
                match = re.search(r'challenges\.cloudflare\.com/turnstile/v0/api\.js\?.*?sitekey=([^&"\']+)', content)
                if match:
                    return match.group(1)

            elif challenge_type == "hcaptcha":
                match = re.search(r'data-sitekey=["\']([^"\']+)', content)
                if match:
                    return match.group(1)

            elif challenge_type in ("recaptcha_v2", "recaptcha_v3"):
                # data-sitekey attribute
                match = re.search(r'data-sitekey=["\']([^"\']+)', content)
                if match:
                    return match.group(1)
                # render parameter in script tag
                match = re.search(r'recaptcha/api\.js\?.*?render=([^&"\']+)', content)
                if match:
                    return match.group(1)

        except Exception as e:
            logger.debug("Sitekey extraction error: %s", e)

        return None

    async def _solve(self, challenge_type: str, sitekey: str, page_url: str) -> Optional[str]:
        """Send challenge to CapSolver and poll for result."""
        task_type_map = {
            "cloudflare_turnstile": "AntiTurnstileTaskProxyLess",
            "hcaptcha": "HCaptchaTaskProxyLess",
            "recaptcha_v2": "ReCaptchaV2TaskProxyLess",
            "recaptcha_v3": "ReCaptchaV3TaskProxyLess",
        }
        task_type = task_type_map.get(challenge_type)
        if not task_type:
            return None

        task = {
            "type": task_type,
            "websiteURL": page_url,
            "websiteKey": sitekey,
        }
        if challenge_type == "recaptcha_v3":
            task["pageAction"] = "verify"
            task["minScore"] = 0.7

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                # Create task
                resp = await client.post(
                    f"{CAPSOLVER_API_BASE}/createTask",
                    json={"clientKey": self.api_key, "task": task},
                )
                data = resp.json()
                if data.get("errorId", 0) != 0:
                    logger.warning("CapSolver createTask error: %s", data.get("errorDescription", ""))
                    return None

                task_id = data.get("taskId")
                if not task_id:
                    return None

                # Poll for result (max 60s)
                for _ in range(20):
                    await asyncio.sleep(3)
                    resp = await client.post(
                        f"{CAPSOLVER_API_BASE}/getTaskResult",
                        json={"clientKey": self.api_key, "taskId": task_id},
                    )
                    result = resp.json()
                    status = result.get("status", "")
                    if status == "ready":
                        solution = result.get("solution", {})
                        return solution.get("token") or solution.get("gRecaptchaResponse") or solution.get("captcha_key")
                    if status == "failed":
                        logger.warning("CapSolver task failed: %s", result.get("errorDescription", ""))
                        return None

                logger.warning("CapSolver polling timeout for task %s", task_id)
                return None

        except Exception as e:
            logger.warning("CapSolver API error: %s(%s)", type(e).__name__, e)
            return None

    async def _inject_token(self, page, challenge_type: str, token: str) -> bool:
        """Inject the solved token into the page and submit."""
        try:
            if challenge_type == "cloudflare_turnstile":
                await page.evaluate(f"""() => {{
                    const el = document.querySelector('[name="cf-turnstile-response"]') ||
                               document.querySelector('input[name="cf-turnstile-response"]');
                    if (el) {{ el.value = '{token}'; }}
                    const cb = document.querySelector('[data-callback]');
                    if (cb) {{
                        const fnName = cb.getAttribute('data-callback');
                        if (window[fnName]) window[fnName]('{token}');
                    }}
                    // Try submitting the challenge form
                    const form = document.getElementById('challenge-form');
                    if (form) form.submit();
                }}""")
                return True

            elif challenge_type == "hcaptcha":
                await page.evaluate(f"""() => {{
                    const textarea = document.querySelector('textarea[name="h-captcha-response"]') ||
                                     document.querySelector('[name="h-captcha-response"]');
                    if (textarea) {{ textarea.value = '{token}'; textarea.innerHTML = '{token}'; }}
                    const el = document.querySelector('[data-hcaptcha-widget-id]');
                    if (el) {{
                        const cb = el.getAttribute('data-callback');
                        if (cb && window[cb]) window[cb]('{token}');
                    }}
                }}""")
                return True

            elif challenge_type in ("recaptcha_v2", "recaptcha_v3"):
                await page.evaluate(f"""() => {{
                    const textarea = document.getElementById('g-recaptcha-response') ||
                                     document.querySelector('[name="g-recaptcha-response"]');
                    if (textarea) {{ textarea.value = '{token}'; textarea.innerHTML = '{token}'; }}
                    // Trigger callback if available
                    if (typeof ___grecaptcha_cfg !== 'undefined') {{
                        const clients = ___grecaptcha_cfg.clients || {{}};
                        for (const key in clients) {{
                            const client = clients[key];
                            if (client && client.S && client.S.callback) {{
                                client.S.callback('{token}');
                            }}
                        }}
                    }}
                }}""")
                return True

        except Exception as e:
            logger.warning("Token injection error: %s", e)
        return False
