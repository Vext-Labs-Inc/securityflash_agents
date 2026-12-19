"""Playwright stealth utilities — make headless browser look like a real user.

Counters common bot detection:
- navigator.webdriver = true → patched to false
- Headless Chrome user-agent → realistic Chrome UA
- Missing plugins/languages → injected
- Predictable timing → human-like delays
- Empty WebGL/Canvas → realistic fingerprints
- WebRTC IP leak → disabled
- Canvas fingerprinting → randomized noise
"""

import random
import asyncio
import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)

# Realistic Chrome user agents (Chrome 132-133, Feb 2026)
CHROME_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/133.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/132.0.0.0 Safari/537.36",
]

# Firefox user agents for Camoufox reference (Firefox 134)
FIREFOX_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:134.0) Gecko/20100101 Firefox/134.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:134.0) Gecko/20100101 Firefox/134.0",
    "Mozilla/5.0 (X11; Linux x86_64; rv:134.0) Gecko/20100101 Firefox/134.0",
]

# Accept-Language rotation pool
ACCEPT_LANGUAGES = [
    "en-US,en;q=0.9",
    "en-GB,en;q=0.9",
    "en-US,en;q=0.9,es;q=0.8",
    "en-US,en;q=0.9,fr;q=0.8",
    "en,en-US;q=0.9",
]

# Stealth JavaScript to inject on every page load
STEALTH_JS = """
// === STEALTH: Remove webdriver flag (critical — most WAFs check this first) ===
Object.defineProperty(navigator, 'webdriver', { get: () => false });

// === STEALTH: Override plugins to look like a real browser ===
Object.defineProperty(navigator, 'plugins', {
    get: () => {
        const plugins = [
            { name: 'Chrome PDF Plugin', filename: 'internal-pdf-viewer', description: 'Portable Document Format' },
            { name: 'Chrome PDF Viewer', filename: 'mhjfbmdgcfjbbpaeojofohoefgiehjai', description: '' },
            { name: 'Native Client', filename: 'internal-nacl-plugin', description: '' },
        ];
        plugins.length = 3;
        return plugins;
    },
});

// === STEALTH: Override languages ===
Object.defineProperty(navigator, 'languages', { get: () => ['en-US', 'en'] });
Object.defineProperty(navigator, 'language', { get: () => 'en-US' });

// === STEALTH: Fix chrome.runtime (missing in headless = bot fingerprint) ===
if (!window.chrome) window.chrome = {};
if (!window.chrome.runtime) {
    window.chrome.runtime = {
        connect: function() {},
        sendMessage: function() {},
        onMessage: { addListener: function() {} },
    };
}

// === STEALTH: Override permissions query ===
const originalQuery = window.navigator.permissions.query.bind(window.navigator.permissions);
window.navigator.permissions.query = (parameters) => {
    if (parameters.name === 'notifications') {
        return Promise.resolve({ state: Notification.permission });
    }
    return originalQuery(parameters);
};

// === STEALTH: Fix Platform ===
Object.defineProperty(navigator, 'platform', { get: () => 'Win32' });

// === STEALTH: Fix hardwareConcurrency (headless often reports 1) ===
Object.defineProperty(navigator, 'hardwareConcurrency', { get: () => 8 });

// === STEALTH: Fix deviceMemory ===
Object.defineProperty(navigator, 'deviceMemory', { get: () => 8 });

// === STEALTH: Override connection type (missing in headless) ===
if (navigator.connection) {
    Object.defineProperty(navigator.connection, 'rtt', { get: () => 50 });
}

// === STEALTH: Fix WebGL vendor/renderer (headless shows "Google Inc." / "ANGLE") ===
const getParameter = WebGLRenderingContext.prototype.getParameter;
WebGLRenderingContext.prototype.getParameter = function(parameter) {
    if (parameter === 37445) return 'Intel Inc.';           // UNMASKED_VENDOR_WEBGL
    if (parameter === 37446) return 'Intel Iris OpenGL Engine'; // UNMASKED_RENDERER_WEBGL
    return getParameter.call(this, parameter);
};

// === STEALTH: Prevent iframe detection ===
try {
    Object.defineProperty(HTMLIFrameElement.prototype, 'contentWindow', {
        get: function() {
            return window;
        }
    });
} catch(e) {}

// === STEALTH: WebRTC leak prevention (hide real pod IP behind proxy) ===
Object.defineProperty(navigator, 'mediaDevices', {
    get: () => undefined,
    configurable: true,
});
window.RTCPeerConnection = undefined;
window.webkitRTCPeerConnection = undefined;
window.mozRTCPeerConnection = undefined;

// === STEALTH: Canvas fingerprint randomization ===
// Inject tiny noise into canvas toDataURL so each agent has unique fingerprint
(function() {
    const _origToDataURL = HTMLCanvasElement.prototype.toDataURL;
    HTMLCanvasElement.prototype.toDataURL = function(type, quality) {
        // Only inject noise for 2d canvases (not WebGL)
        const ctx = this.getContext('2d');
        if (ctx) {
            const imageData = ctx.getImageData(0, 0, Math.min(this.width, 16), Math.min(this.height, 16));
            const data = imageData.data;
            // Add tiny noise to a few pixels (imperceptible but changes hash)
            for (let i = 0; i < Math.min(data.length, 64); i += 4) {
                data[i] = data[i] ^ (Math.random() > 0.5 ? 1 : 0);       // R channel +-1
                data[i+1] = data[i+1] ^ (Math.random() > 0.5 ? 1 : 0);   // G channel +-1
            }
            ctx.putImageData(imageData, 0, 0);
        }
        return _origToDataURL.call(this, type, quality);
    };

    const _origToBlob = HTMLCanvasElement.prototype.toBlob;
    HTMLCanvasElement.prototype.toBlob = function(callback, type, quality) {
        // Trigger toDataURL first to inject noise, then use original toBlob
        this.toDataURL(type, quality);
        return _origToBlob.call(this, callback, type, quality);
    };
})();
"""


async def apply_stealth(context) -> None:
    """Apply stealth settings to a browser context.

    Call this AFTER creating the context, BEFORE navigating.
    Injects anti-fingerprint JavaScript on every page load.
    """
    await context.add_init_script(STEALTH_JS)
    logger.info("Browser stealth applied (webdriver, plugins, UA, WebGL, WebRTC, Canvas)")


def _extract_chrome_version(ua: str) -> str:
    """Extract Chrome version from UA string (e.g. '133' from 'Chrome/133.0.0.0')."""
    match = re.search(r'Chrome/(\d+)', ua)
    return match.group(1) if match else "133"


def get_stealth_context_options(proxy_config: Optional[dict] = None) -> dict:
    """Return browser context options that reduce bot detection.

    Pass the result to browser.new_context(**options).
    """
    ua = random.choice(CHROME_USER_AGENTS)
    chrome_version = _extract_chrome_version(ua)

    # Randomize viewport from common screen sizes
    viewports = [
        {"width": 1366, "height": 768},
        {"width": 1440, "height": 900},
        {"width": 1536, "height": 864},
        {"width": 1920, "height": 1080},
        {"width": 1680, "height": 1050},
    ]
    viewport = random.choice(viewports)

    # Randomize timezone
    timezones = [
        "America/New_York", "America/Chicago",
        "America/Los_Angeles", "America/Denver",
        "Europe/London", "Europe/Berlin",
    ]

    # Dynamic Sec-CH-UA matching the selected UA version
    accept_lang = random.choice(ACCEPT_LANGUAGES)

    opts = {
        "user_agent": ua,
        "viewport": viewport,
        "locale": "en-US",
        "timezone_id": random.choice(timezones),
        "color_scheme": "light",
        "has_touch": False,
        "is_mobile": False,
        "java_script_enabled": True,
        "extra_http_headers": {
            "Accept-Language": accept_lang,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
            "Sec-Ch-Ua": f'"Chromium";v="{chrome_version}", "Google Chrome";v="{chrome_version}", "Not-A.Brand";v="99"',
            "Sec-Ch-Ua-Mobile": "?0",
            "Sec-Ch-Ua-Platform": '"Windows"',
            "Upgrade-Insecure-Requests": "1",
        },
    }

    if proxy_config:
        opts["proxy"] = proxy_config

    logger.debug("Stealth context: UA=%s viewport=%s", ua[:40], viewport)
    return opts


def get_camoufox_options(proxy_config: Optional[dict] = None, geoip: bool = True) -> dict:
    """Build options for AsyncCamoufox constructor.

    Camoufox handles fingerprint spoofing at C++ level — no JS injection needed.
    Real Firefox NSS TLS stack gives authentic JA4+ fingerprint.

    Returns dict to unpack into AsyncCamoufox(**opts).
    """
    # window= takes a (width, height) tuple for actual browser window size
    # screen= requires browserforge.fingerprints.Screen — use window instead
    windows = [
        (1366, 768),
        (1440, 900),
        (1536, 864),
        (1920, 1080),
        (1680, 1050),
    ]
    chosen_window = random.choice(windows)

    opts = {
        "headless": "virtual",  # Uses Xvfb automatically — no display needed
        "humanize": True,       # Built-in basic mouse humanization
        "geoip": geoip,         # Auto-set timezone/locale/WebRTC from proxy IP
        "window": chosen_window,
        "block_images": False,  # Need images for visual testing
    }

    if proxy_config:
        opts["proxy"] = proxy_config
        logger.debug("Camoufox proxy: %s", proxy_config.get("server", ""))

    logger.debug("Camoufox options: window=%s geoip=%s", chosen_window, geoip)
    return opts


async def human_delay(min_ms: int = 500, max_ms: int = 2000) -> None:
    """Random human-like delay between actions."""
    delay = random.randint(min_ms, max_ms) / 1000.0
    await asyncio.sleep(delay)
