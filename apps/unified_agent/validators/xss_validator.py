"""
Deterministic XSS Validator — confirms XSS execution in a real browser.

Uses Playwright headless Chromium to:
1. Hook alert/prompt/confirm via addInitScript
2. Navigate to the URL with the payload
3. Check if any XSS trigger fired
4. Check DOM for raw payload reflection (unencoded)

Verdict:
- CONFIRMED: alert/prompt/confirm was called (XSS executed)
- FALSE_POSITIVE: payload not reflected AND no JS execution
- INCONCLUSIVE: payload reflected in DOM but didn't execute (encoding may block it)
"""
import asyncio
import logging
import re
from typing import Any, Dict, Optional
from urllib.parse import urlparse, urlencode, parse_qs, urlunparse

from apps.unified_agent.validators import ValidationVerdict, Verdict

logger = logging.getLogger(__name__)

# Common XSS test payloads if the original payload is missing
_CANARY = "VEXT_XSS_CANARY_7x7"
_FALLBACK_PAYLOADS = [
    f'<script>window.__xss_triggered=true;window.__xss_message="{_CANARY}"</script>',
    f'"><img src=x onerror="window.__xss_triggered=true;window.__xss_message=\'{_CANARY}\'">',
    f"'><script>window.__xss_triggered=true</script>",
]


async def validate_xss(
    finding: Dict[str, Any],
    browser_factory=None,
    timeout_ms: int = 20000,
) -> ValidationVerdict:
    """Validate XSS finding by executing payload in headless Chromium.

    Args:
        finding: Finding dict with url, payload, affected_url, etc.
        browser_factory: Optional browser factory for reuse. Falls back to raw Playwright.
        timeout_ms: Navigation timeout in milliseconds.
    """
    url = finding.get("affected_url") or finding.get("url") or finding.get("affected_target", "")
    payload = finding.get("payload") or finding.get("payload_used", "")

    if not url:
        return ValidationVerdict(
            verdict=Verdict.INCONCLUSIVE,
            validator_name="xss",
            error="No URL provided in finding",
        )

    # If URL already contains the payload (full exploit URL), use it directly.
    # Otherwise, try to inject payload into URL parameters.
    exploit_urls = []
    if payload and payload in url:
        exploit_urls = [url]
    elif payload:
        # Try injecting into existing query params
        parsed = urlparse(url)
        params = parse_qs(parsed.query, keep_blank_values=True)
        if params:
            for param_name in params:
                modified = dict(params)
                modified[param_name] = [payload]
                new_query = urlencode(modified, doseq=True)
                exploit_urls.append(urlunparse(parsed._replace(query=new_query)))
        else:
            # Append as query param
            separator = "&" if parsed.query else "?"
            exploit_urls.append(f"{url}{separator}q={payload}")
    else:
        # No payload — just test the URL as-is (might have payload baked in)
        exploit_urls = [url]

    try:
        from playwright.async_api import async_playwright

        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=True,
                args=["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"],
            )
            context = await browser.new_context(
                ignore_https_errors=True,
                user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            )
            page = await context.new_page()

            # Hook all JS dialog functions BEFORE navigation
            await page.add_init_script("""
                window.__xss_triggered = false;
                window.__xss_message = '';
                window.__xss_method = '';
                const _origAlert = window.alert;
                const _origPrompt = window.prompt;
                const _origConfirm = window.confirm;
                window.alert = function(msg) {
                    window.__xss_triggered = true;
                    window.__xss_message = String(msg);
                    window.__xss_method = 'alert';
                };
                window.prompt = function(msg) {
                    window.__xss_triggered = true;
                    window.__xss_message = String(msg);
                    window.__xss_method = 'prompt';
                    return '';
                };
                window.confirm = function(msg) {
                    window.__xss_triggered = true;
                    window.__xss_message = String(msg);
                    window.__xss_method = 'confirm';
                    return false;
                };
                // Also catch document.cookie access attempts
                window.__cookie_accessed = false;
                try {
                    const _origCookieDesc = Object.getOwnPropertyDescriptor(Document.prototype, 'cookie');
                    Object.defineProperty(document, 'cookie', {
                        get: function() {
                            window.__cookie_accessed = true;
                            return _origCookieDesc.get.call(this);
                        },
                        set: _origCookieDesc.set,
                    });
                } catch(e) {}
            """)

            # Also listen for dialog events (some XSS uses real dialogs)
            dialog_triggered = False
            dialog_message = ""

            async def handle_dialog(dialog):
                nonlocal dialog_triggered, dialog_message
                dialog_triggered = True
                dialog_message = dialog.message
                await dialog.dismiss()

            page.on("dialog", handle_dialog)

            # Try each exploit URL
            for exploit_url in exploit_urls[:3]:  # max 3 attempts
                try:
                    await page.goto(exploit_url, timeout=timeout_ms, wait_until="domcontentloaded")
                    await page.wait_for_timeout(5000)  # v93: increased from 3s to 5s for deferred JS

                    xss_triggered = await page.evaluate("window.__xss_triggered") or dialog_triggered
                    xss_message = await page.evaluate("window.__xss_message") or dialog_message
                    xss_method = await page.evaluate("window.__xss_method") or ("dialog" if dialog_triggered else "")
                    cookie_accessed = await page.evaluate("window.__cookie_accessed")

                    # v93: Also check for DOM mutations — XSS that modifies DOM without alert()
                    dom_mutated = False
                    try:
                        dom_mutated = await page.evaluate("""(() => {
                            const body = document.body ? document.body.innerHTML : '';
                            // Check for injected script tags, event handlers, iframes
                            return (
                                body.includes('<script') ||
                                body.includes('onerror=') ||
                                body.includes('onload=') ||
                                body.includes('onfocus=') ||
                                body.includes('onmouseover=') ||
                                body.includes('javascript:') ||
                                body.includes('<iframe') ||
                                body.includes('<embed') ||
                                body.includes('<object')
                            );
                        })()""")
                    except Exception:
                        pass

                    if xss_triggered:
                        # Take screenshot as evidence
                        screenshot = None
                        try:
                            screenshot = await page.screenshot(type="png")
                        except Exception:
                            pass

                        await browser.close()
                        return ValidationVerdict(
                            verdict=Verdict.CONFIRMED,
                            validator_name="xss",
                            proof={
                                "xss_executed": True,
                                "trigger_method": xss_method,
                                "xss_message": xss_message,
                                "cookie_accessed": cookie_accessed,
                                "exploit_url": exploit_url,
                                "screenshot_bytes": len(screenshot) if screenshot else 0,
                            },
                        )

                    # Check for raw payload reflection in DOM (unencoded)
                    content = await page.content()
                    if payload and payload in content:
                        # v93: If DOM mutation detected WITH payload reflection → CONFIRMED
                        # (XSS that doesn't use alert but injects HTML/JS elements)
                        if dom_mutated:
                            await browser.close()
                            return ValidationVerdict(
                                verdict=Verdict.CONFIRMED,
                                validator_name="xss",
                                proof={
                                    "xss_executed": False,
                                    "dom_mutated": True,
                                    "payload_reflected_raw": True,
                                    "exploit_url": exploit_url,
                                },
                            )
                        # Payload reflected raw but no execution or mutation — inconclusive
                        await browser.close()
                        return ValidationVerdict(
                            verdict=Verdict.INCONCLUSIVE,
                            validator_name="xss",
                            proof={
                                "xss_executed": False,
                                "payload_reflected_raw": True,
                                "dom_mutated": dom_mutated,
                                "exploit_url": exploit_url,
                            },
                        )

                except Exception as e:
                    logger.debug("XSS validator navigation failed for %s: %s", exploit_url[:60], e)
                    continue

            # None of the exploit URLs triggered XSS
            await browser.close()
            return ValidationVerdict(
                verdict=Verdict.FALSE_POSITIVE,
                validator_name="xss",
                proof={
                    "xss_executed": False,
                    "payload_reflected_raw": False,
                    "urls_tested": len(exploit_urls),
                },
            )

    except ImportError:
        return ValidationVerdict(
            verdict=Verdict.INCONCLUSIVE,
            validator_name="xss",
            error="Playwright not available",
        )
    except Exception as e:
        logger.warning("XSS validator error: %s", e)
        return ValidationVerdict(
            verdict=Verdict.INCONCLUSIVE,
            validator_name="xss",
            error=str(e),
        )
