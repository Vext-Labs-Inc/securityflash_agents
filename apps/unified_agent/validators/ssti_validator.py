"""
Deterministic SSTI Validator — confirms Server-Side Template Injection.

Uses mathematical expression evaluation to prove code execution:
- Inject {{7*7}} → check for "49" in response
- Inject {{7*'7'}} → check for "7777777" (Jinja2/Twig)
- Inject ${7*7} → check for "49" (Freemarker/Velocity)
- Inject #{7*7} → check for "49" (Ruby ERB)

Verdict:
- CONFIRMED: Expression result appears in response (code executed server-side)
- FALSE_POSITIVE: Expression echoed literally (no evaluation)
- INCONCLUSIVE: Errors or ambiguous response
"""
import asyncio
import logging
from typing import Any, Dict
from urllib.parse import urlparse, urlencode, parse_qs, urlunparse

from apps.unified_agent.validators import ValidationVerdict, Verdict

logger = logging.getLogger(__name__)

# (payload, literal_form, evaluated_result, engine_hint)
SSTI_PROBES = [
    ("{{7*7}}", "{{7*7}}", "49", "jinja2/twig"),
    ("{{7*'7'}}", "{{7*'7'}}", "7777777", "jinja2"),
    ("${7*7}", "${7*7}", "49", "freemarker/velocity"),
    ("#{7*7}", "#{7*7}", "49", "ruby_erb"),
    ("{{config}}", "{{config}}", "<Config", "jinja2_config"),
    ("<%= 7*7 %>", "<%= 7*7 %>", "49", "erb"),
    ("${T(java.lang.Runtime)}", "${T(java.lang.Runtime)}", "java.lang.Runtime", "spring_el"),
]


async def validate_ssti(
    finding: Dict[str, Any],
    http_client=None,
    timeout: float = 15.0,
) -> ValidationVerdict:
    """Validate SSTI by injecting math expressions and checking for evaluation."""
    url = finding.get("affected_url") or finding.get("url") or finding.get("affected_target", "")
    param = finding.get("vulnerable_parameter") or finding.get("parameter", "")

    if not url:
        return ValidationVerdict(
            verdict=Verdict.INCONCLUSIVE,
            validator_name="ssti",
            error="No URL provided",
        )

    try:
        import httpx

        client = http_client or httpx.AsyncClient(
            timeout=timeout,
            verify=False,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
        )
        should_close = http_client is None

        try:
            parsed = urlparse(url)
            params = parse_qs(parsed.query, keep_blank_values=True)

            target_param = param
            if not target_param and params:
                target_param = list(params.keys())[0]
            if not target_param:
                target_param = "name"

            proof: Dict[str, Any] = {}

            for payload, literal, expected, engine in SSTI_PROBES[:5]:
                test_params = dict(params)
                test_params[target_param] = [payload]
                test_url = urlunparse(parsed._replace(query=urlencode(test_params, doseq=True)))

                try:
                    resp = await client.get(test_url)
                    body = resp.text

                    # Check if the expression was EVALUATED (result in response)
                    if expected in body and literal not in body:
                        proof["expression_evaluated"] = True
                        proof["payload"] = payload
                        proof["expected_result"] = expected
                        proof["engine_hint"] = engine
                        proof["response_excerpt"] = body[:500]
                        if should_close:
                            await client.aclose()
                        return ValidationVerdict(
                            verdict=Verdict.CONFIRMED,
                            validator_name="ssti",
                            proof=proof,
                        )

                    # If literal is in response, template isn't processing it
                    if literal in body:
                        proof.setdefault("literal_reflected", []).append(payload)

                except Exception as e:
                    logger.debug("SSTI probe failed for %s: %s", payload, e)
                    continue

            if should_close:
                await client.aclose()

            return ValidationVerdict(
                verdict=Verdict.FALSE_POSITIVE,
                validator_name="ssti",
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
            validator_name="ssti",
            error="httpx not available",
        )
    except Exception as e:
        logger.warning("SSTI validator error: %s", e)
        return ValidationVerdict(
            verdict=Verdict.INCONCLUSIVE,
            validator_name="ssti",
            error=str(e),
        )
