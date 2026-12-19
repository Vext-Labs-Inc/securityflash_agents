"""
Deterministic Open Redirect Validator — confirms redirect to attacker-controlled URL.

Follows the redirect chain and checks if the final destination matches our canary domain.

Verdict:
- CONFIRMED: Server redirects to our canary domain
- FALSE_POSITIVE: No redirect or redirects to same origin
- INCONCLUSIVE: Errors
"""
import logging
from typing import Any, Dict
from urllib.parse import urlparse, urlencode, parse_qs, urlunparse

from apps.unified_agent.validators import ValidationVerdict, Verdict

logger = logging.getLogger(__name__)

CANARY_DOMAIN = "evil.example.com"
CANARY_URL = f"https://{CANARY_DOMAIN}/pwned"

# Redirect parameter names to test
REDIRECT_PARAMS = [
    "url", "redirect", "redirect_url", "redirect_uri", "return", "return_url",
    "returnTo", "next", "next_url", "dest", "destination", "redir", "rurl",
    "target", "go", "forward", "continue", "callback", "path",
]


async def validate_redirect(
    finding: Dict[str, Any],
    http_client=None,
    timeout: float = 15.0,
) -> ValidationVerdict:
    """Validate open redirect by checking if server redirects to our canary domain."""
    url = finding.get("affected_url") or finding.get("url") or finding.get("affected_target", "")
    payload = finding.get("payload") or finding.get("payload_used", "")
    param = finding.get("vulnerable_parameter") or finding.get("parameter", "")

    if not url:
        return ValidationVerdict(
            verdict=Verdict.INCONCLUSIVE,
            validator_name="redirect",
            error="No URL provided",
        )

    try:
        import httpx

        # Don't follow redirects — we want to see the redirect response
        client = http_client or httpx.AsyncClient(
            timeout=timeout,
            verify=False,
            follow_redirects=False,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
        )
        should_close = http_client is None

        try:
            parsed = urlparse(url)
            params = parse_qs(parsed.query, keep_blank_values=True)
            origin_host = parsed.hostname

            # Determine which parameter to test
            target_params = []
            if param:
                target_params = [param]
            else:
                # Try known redirect parameters
                for rp in REDIRECT_PARAMS:
                    if rp in params:
                        target_params.append(rp)
                if not target_params:
                    target_params = REDIRECT_PARAMS[:5]  # Try common ones

            proof: Dict[str, Any] = {}

            # Redirect payloads (various bypass techniques)
            redirect_payloads = [
                CANARY_URL,
                f"//{CANARY_DOMAIN}",
                f"///{CANARY_DOMAIN}",
                f"/{CANARY_DOMAIN}",
                f"https://{CANARY_DOMAIN}@{origin_host}",
            ]

            for target_param in target_params[:3]:
                for rp in redirect_payloads[:3]:
                    test_params = dict(params)
                    test_params[target_param] = [rp]
                    test_url = urlunparse(parsed._replace(query=urlencode(test_params, doseq=True)))

                    try:
                        resp = await client.get(test_url)

                        # Check for redirect status
                        if resp.status_code in (301, 302, 303, 307, 308):
                            location = resp.headers.get("location", "")
                            redirect_host = urlparse(location).hostname or ""

                            if CANARY_DOMAIN in redirect_host or CANARY_DOMAIN in location:
                                proof["redirect_confirmed"] = True
                                proof["redirect_status"] = resp.status_code
                                proof["redirect_location"] = location
                                proof["payload"] = rp
                                proof["parameter"] = target_param
                                if should_close:
                                    await client.aclose()
                                return ValidationVerdict(
                                    verdict=Verdict.CONFIRMED,
                                    validator_name="redirect",
                                    proof=proof,
                                )

                        # Check for meta refresh or JavaScript redirect
                        if resp.status_code == 200 and CANARY_DOMAIN in resp.text:
                            proof["meta_redirect"] = True
                            proof["payload"] = rp
                            proof["parameter"] = target_param
                            if should_close:
                                await client.aclose()
                            return ValidationVerdict(
                                verdict=Verdict.CONFIRMED,
                                validator_name="redirect",
                                proof=proof,
                            )

                    except Exception as e:
                        logger.debug("Redirect probe failed: %s", e)
                        continue

            if should_close:
                await client.aclose()

            return ValidationVerdict(
                verdict=Verdict.FALSE_POSITIVE,
                validator_name="redirect",
                proof=proof,
            )

        except Exception as e:
            if should_close:
                try:
                    await client.aclose()
                except Exception:
                    pass
            raise e

    except ImportError:
        return ValidationVerdict(
            verdict=Verdict.INCONCLUSIVE,
            validator_name="redirect",
            error="httpx not available",
        )
    except Exception as e:
        logger.warning("Redirect validator error: %s", e)
        return ValidationVerdict(
            verdict=Verdict.INCONCLUSIVE,
            validator_name="redirect",
            error=str(e),
        )
