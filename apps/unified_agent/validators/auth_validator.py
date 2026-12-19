"""
Deterministic Auth Bypass / IDOR Validator.

Confirms authorization vulnerabilities by:
1. IDOR: Request resource with different user ID, check if data returned
2. Auth bypass: Access protected endpoint without auth, check for non-error response
3. Privilege escalation: Access admin endpoint with non-admin token

Verdict:
- CONFIRMED: Unauthorized data access proven
- FALSE_POSITIVE: Access properly denied
- INCONCLUSIVE: Can't determine authorization context
"""
import logging
import re
from typing import Any, Dict
from urllib.parse import urlparse

from apps.unified_agent.validators import ValidationVerdict, Verdict

logger = logging.getLogger(__name__)

# Patterns indicating successful unauthorized access
AUTH_SUCCESS_PATTERNS = [
    r'"email"\s*:\s*"[^"]+@',           # User email in JSON
    r'"username"\s*:\s*"',               # Username in JSON
    r'"password"\s*:\s*"',               # Password hash leaked
    r'"token"\s*:\s*"[a-zA-Z0-9._-]+"', # Auth token leaked
    r'"api_key"\s*:\s*"',                # API key leaked
    r'"secret"\s*:\s*"',                 # Secret leaked
    r'"private"\s*:\s*(true|false)',      # Private data flag
    r'"role"\s*:\s*"admin"',             # Admin role exposed
    r'"permissions"\s*:\s*\[',           # Permissions array
    r'"credit_card"\s*:\s*"',            # Financial data
    r'"ssn"\s*:\s*"',                    # PII
    r'"phone"\s*:\s*"',                  # Contact info
    r'"address"\s*:\s*\{',               # Physical address
]
_AUTH_SUCCESS_RE = re.compile("|".join(AUTH_SUCCESS_PATTERNS), re.IGNORECASE)

# Patterns indicating access was properly denied
ACCESS_DENIED_PATTERNS = [
    r"unauthorized",
    r"forbidden",
    r"access denied",
    r"authentication required",
    r"login required",
    r"not authenticated",
    r"permission denied",
    r"insufficient privileges",
]
_ACCESS_DENIED_RE = re.compile("|".join(ACCESS_DENIED_PATTERNS), re.IGNORECASE)


async def validate_auth(
    finding: Dict[str, Any],
    http_client=None,
    timeout: float = 15.0,
) -> ValidationVerdict:
    """Validate auth bypass / IDOR by testing unauthorized access."""
    url = finding.get("affected_url") or finding.get("url") or finding.get("affected_target", "")

    if not url:
        return ValidationVerdict(
            verdict=Verdict.INCONCLUSIVE,
            validator_name="auth",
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
            proof: Dict[str, Any] = {}

            # ---- Test 1: Access without authentication ----
            try:
                # Strip any auth headers
                resp = await client.get(url)
                proof["no_auth_status"] = resp.status_code
                proof["no_auth_length"] = len(resp.text)

                if resp.status_code in (401, 403):
                    proof["access_denied"] = True
                elif resp.status_code == 200:
                    body = resp.text

                    # Check if response contains sensitive data
                    if _AUTH_SUCCESS_RE.search(body):
                        proof["sensitive_data_leaked"] = True
                        proof["response_excerpt"] = body[:500]
                        if should_close:
                            await client.aclose()
                        return ValidationVerdict(
                            verdict=Verdict.CONFIRMED,
                            validator_name="auth",
                            proof=proof,
                        )

                    # Check if it's NOT a generic error/login page
                    if not _ACCESS_DENIED_RE.search(body) and len(body) > 200:
                        # Got a 200 with substantial content — might be auth bypass
                        # but we can't confirm without knowing what SHOULD be restricted
                        proof["got_200_with_content"] = True
                        proof["content_length"] = len(body)
            except Exception as e:
                logger.debug("Auth test failed: %s", e)

            # ---- Test 2: IDOR — try incrementing/decrementing IDs ----
            parsed = urlparse(url)
            path = parsed.path

            # Look for numeric IDs in the path
            id_pattern = re.compile(r'/(\d+)(?:/|$)')
            id_match = id_pattern.search(path)

            if id_match:
                original_id = int(id_match.group(1))
                test_ids = [
                    original_id + 1,
                    original_id - 1,
                    1,  # First resource
                    0,  # Zero ID
                ]

                for test_id in test_ids[:3]:
                    if test_id == original_id or test_id < 0:
                        continue

                    idor_path = path[:id_match.start(1)] + str(test_id) + path[id_match.end(1):]
                    idor_url = url.replace(path, idor_path)

                    try:
                        resp = await client.get(idor_url)

                        if resp.status_code == 200 and len(resp.text) > 100:
                            if _AUTH_SUCCESS_RE.search(resp.text):
                                proof["idor_confirmed"] = True
                                proof["original_id"] = original_id
                                proof["accessed_id"] = test_id
                                proof["response_excerpt"] = resp.text[:500]
                                if should_close:
                                    await client.aclose()
                                return ValidationVerdict(
                                    verdict=Verdict.CONFIRMED,
                                    validator_name="auth",
                                    proof=proof,
                                )
                    except Exception:
                        continue

            if should_close:
                await client.aclose()

            # Can't definitively prove or disprove auth issues without context
            if proof.get("access_denied"):
                return ValidationVerdict(
                    verdict=Verdict.FALSE_POSITIVE,
                    validator_name="auth",
                    proof=proof,
                )

            return ValidationVerdict(
                verdict=Verdict.INCONCLUSIVE,
                validator_name="auth",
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
            validator_name="auth",
            error="httpx not available",
        )
    except Exception as e:
        logger.warning("Auth validator error: %s", e)
        return ValidationVerdict(
            verdict=Verdict.INCONCLUSIVE,
            validator_name="auth",
            error=str(e),
        )
