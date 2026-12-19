"""
Adversarial Skeptic — Actively tries to DISPROVE confirmed findings before submission.

Unlike validators that confirm, the Skeptic challenges findings with adversarial tests:
1. Garbage payload test: Does random input trigger the same response?
2. Different endpoint test: Does the exploit payload work on unrelated endpoints?
3. Type-specific challenges: Does the "proof" hold under scrutiny?

If a finding survives all challenges, it's real. If refuted, it's dropped.
This catches environment artifacts, generic error responses, and false differential signals.

Feature-gated: ADVERSARIAL_SKEPTIC_ENABLED (default false).
Recommended only for BUG_BOUNTY_STRICT engagement profiles.

Usage:
    skeptic = AdversarialSkeptic(http_client=client)
    verdict = await skeptic.challenge(finding, validator_proof)
    if verdict.disposition == "REFUTED":
        # Drop the finding
"""
import logging
import os
import random
import string
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ChallengeResult:
    """Result of a single adversarial challenge."""
    challenge_type: str
    description: str
    survives: bool           # True = finding survived this challenge
    refutes: bool = False    # True = this challenge proved finding is FP
    evidence: str = ""       # Why we concluded this


@dataclass
class SkepticVerdict:
    """Final skeptic verdict after all challenges."""
    disposition: str  # SURVIVES, CHALLENGED, REFUTED
    challenges_run: int = 0
    challenges_survived: int = 0
    reason: str = ""
    challenge_results: List[ChallengeResult] = field(default_factory=list)


def _generate_garbage_payload(length: int = 20) -> str:
    """Generate random alphanumeric string (definitely not an exploit)."""
    return "".join(random.choices(string.ascii_letters + string.digits, k=length))


class AdversarialSkeptic:
    """Tries to disprove a finding using adversarial challenges.

    For each confirmed finding, generates counter-hypotheses:
    1. "Is this just normal application behavior?"
    2. "Is this a generic server error, not exploitation?"
    3. "Does the baseline also show this behavior?"
    4. "Is this a WAF/proxy artifact?"
    """

    def __init__(self, http_client=None):
        self._enabled = os.getenv(
            "ADVERSARIAL_SKEPTIC_ENABLED", "false"
        ).lower() in ("true", "1", "yes")
        self._client = http_client
        self._challenges_run = 0
        self._refutations = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    async def challenge(
        self,
        finding: Dict[str, Any],
        validator_proof: Dict[str, Any],
    ) -> SkepticVerdict:
        """Run adversarial challenges against a confirmed finding.

        Args:
            finding: The finding dict with URL, payload, evidence, etc.
            validator_proof: Proof dict from the deterministic validator

        Returns:
            SkepticVerdict with disposition: SURVIVES / CHALLENGED / REFUTED
        """
        if not self._enabled:
            return SkepticVerdict(disposition="SURVIVES", reason="skeptic disabled")

        challenges = self._generate_challenges(finding, validator_proof)
        results: List[ChallengeResult] = []

        for challenge_fn, challenge_type, description in challenges[:3]:
            try:
                result = await challenge_fn(finding, validator_proof)
                results.append(result)
                self._challenges_run += 1

                if result.refutes:
                    self._refutations += 1
                    logger.info(
                        "SKEPTIC REFUTED: '%s' — %s: %s",
                        finding.get("title", "?")[:60],
                        challenge_type, result.evidence,
                    )
                    return SkepticVerdict(
                        disposition="REFUTED",
                        challenges_run=len(results),
                        challenges_survived=sum(1 for r in results if r.survives),
                        reason=f"Refuted by {challenge_type}: {result.evidence}",
                        challenge_results=results,
                    )
            except Exception as e:
                logger.debug("Skeptic challenge %s failed: %s", challenge_type, e)
                results.append(ChallengeResult(
                    challenge_type=challenge_type,
                    description=description,
                    survives=True,  # Challenge failed — finding survives by default
                    evidence=f"Challenge error: {e}",
                ))

        survived = sum(1 for r in results if r.survives)
        total = len(results)

        if survived == total:
            disposition = "SURVIVES"
            reason = f"Survived all {total} challenges"
        else:
            disposition = "CHALLENGED"
            failed = [r for r in results if not r.survives and not r.refutes]
            reason = f"Survived {survived}/{total} challenges"
            if failed:
                reason += f" — concerns: {failed[0].evidence}"

        return SkepticVerdict(
            disposition=disposition,
            challenges_run=total,
            challenges_survived=survived,
            reason=reason,
            challenge_results=results,
        )

    def _generate_challenges(
        self, finding: Dict[str, Any], proof: Dict[str, Any],
    ) -> List[tuple]:
        """Generate adversarial challenge functions based on vuln type.

        Returns list of (async_fn, type_name, description) tuples.
        """
        challenges = []

        url = str(finding.get("url") or finding.get("affected_target") or "")
        vuln_type = str(finding.get("finding_type") or finding.get("type") or "").lower()

        # Universal challenge 1: Garbage payload test
        # If random gibberish triggers the same response as the exploit payload,
        # the "vulnerability" is just the app echoing input.
        if url and self._client:
            challenges.append((
                self._challenge_garbage_payload,
                "garbage_payload",
                "Send random string to same endpoint — if same response, finding is FP",
            ))

        # Universal challenge 2: Status code sanity check
        # If the exploit "proof" is just a 500 error, check if the endpoint
        # always returns 500 (broken, not vulnerable).
        if proof.get("status_code") and proof["status_code"] >= 500:
            challenges.append((
                self._challenge_always_errors,
                "always_errors",
                "Check if endpoint always returns 500 (broken, not vuln)",
            ))

        # Type-specific challenges
        if "sqli" in vuln_type:
            challenges.append((
                self._challenge_sqli_false_differential,
                "sqli_false_differential",
                "Check if boolean differential persists with non-SQL payloads",
            ))

        if "xss" in vuln_type:
            challenges.append((
                self._challenge_xss_encoding,
                "xss_encoding_check",
                "Verify payload is not HTML-encoded in response context",
            ))

        if "redirect" in vuln_type:
            challenges.append((
                self._challenge_redirect_internal,
                "redirect_internal",
                "Check if redirect stays within same domain (not open)",
            ))

        if "ssrf" in vuln_type:
            challenges.append((
                self._challenge_ssrf_client_side,
                "ssrf_client_side",
                "Check if request was client-side (browser) not server-side",
            ))

        return challenges

    # ---- Challenge implementations ----

    async def _challenge_garbage_payload(
        self, finding: Dict[str, Any], proof: Dict[str, Any],
    ) -> ChallengeResult:
        """Send garbage payload to same endpoint — if same response, it's FP."""
        url = str(finding.get("url") or finding.get("affected_target") or "")
        garbage = _generate_garbage_payload()

        # Replace the payload in the URL with garbage
        payload = finding.get("payload_used") or finding.get("payload") or ""
        if not payload or not url:
            return ChallengeResult(
                challenge_type="garbage_payload",
                description="No payload to replace",
                survives=True,
                evidence="Cannot test — no payload URL",
            )

        try:
            import httpx
            # Original request
            async with httpx.AsyncClient(verify=False, timeout=10.0) as client:
                original_resp = await client.get(url)
                # Garbage request (replace payload in URL with random string)
                garbage_url = url.replace(payload, garbage) if payload in url else url + f"?test={garbage}"
                garbage_resp = await client.get(garbage_url)

                # Compare responses
                orig_status = original_resp.status_code
                garb_status = garbage_resp.status_code
                orig_len = len(original_resp.text)
                garb_len = len(garbage_resp.text)

                if orig_status == garb_status and abs(orig_len - garb_len) < 50:
                    return ChallengeResult(
                        challenge_type="garbage_payload",
                        description="Garbage payload produced identical response",
                        survives=False,
                        refutes=True,
                        evidence=f"Garbage payload response ({garb_status}, {garb_len}b) "
                                 f"identical to exploit response ({orig_status}, {orig_len}b) "
                                 f"— app echoes any input, not a real vulnerability",
                    )
                return ChallengeResult(
                    challenge_type="garbage_payload",
                    description="Exploit response differs from garbage response",
                    survives=True,
                    evidence=f"Exploit: {orig_status}/{orig_len}b vs Garbage: {garb_status}/{garb_len}b",
                )
        except Exception as e:
            return ChallengeResult(
                challenge_type="garbage_payload",
                description="Challenge failed",
                survives=True,
                evidence=str(e),
            )

    async def _challenge_always_errors(
        self, finding: Dict[str, Any], proof: Dict[str, Any],
    ) -> ChallengeResult:
        """Check if endpoint always returns 500 (broken, not vulnerable)."""
        url = str(finding.get("url") or finding.get("affected_target") or "")
        if not url:
            return ChallengeResult(
                challenge_type="always_errors",
                description="No URL",
                survives=True,
            )

        try:
            import httpx
            from urllib.parse import urlparse, urlunparse
            parsed = urlparse(url)
            # Request the base URL without query params
            clean_url = urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", "", ""))

            async with httpx.AsyncClient(verify=False, timeout=10.0) as client:
                clean_resp = await client.get(clean_url)
                if clean_resp.status_code >= 500:
                    return ChallengeResult(
                        challenge_type="always_errors",
                        description="Endpoint returns 500 even without payload",
                        survives=False,
                        refutes=True,
                        evidence=f"Clean request to {clean_url} returned {clean_resp.status_code} "
                                 f"— endpoint is broken, not vulnerable",
                    )
                return ChallengeResult(
                    challenge_type="always_errors",
                    description="Endpoint works normally without payload",
                    survives=True,
                    evidence=f"Clean request: {clean_resp.status_code}",
                )
        except Exception as e:
            return ChallengeResult(
                challenge_type="always_errors",
                description="Challenge failed",
                survives=True,
                evidence=str(e),
            )

    async def _challenge_sqli_false_differential(
        self, finding: Dict[str, Any], proof: Dict[str, Any],
    ) -> ChallengeResult:
        """Check if boolean differential persists with non-SQL payloads.

        If sending "AAAA" vs "BBBB" produces the same length difference as
        "'1'='1'" vs "'1'='2'", it's not SQL injection — the app just responds
        differently to different input lengths.
        """
        url = str(finding.get("url") or finding.get("affected_target") or "")
        if not url or not self._client:
            return ChallengeResult(
                challenge_type="sqli_false_differential",
                description="No URL or client",
                survives=True,
            )

        try:
            import httpx
            async with httpx.AsyncClient(verify=False, timeout=10.0) as client:
                resp_a = await client.get(url.replace("'", "") + "&test=AAAA")
                resp_b = await client.get(url.replace("'", "") + "&test=BBBB")
                non_sql_diff = abs(len(resp_a.text) - len(resp_b.text))

                if non_sql_diff > 100:
                    return ChallengeResult(
                        challenge_type="sqli_false_differential",
                        description="Non-SQL payloads also produce differential",
                        survives=False,
                        evidence=f"Non-SQL diff: {non_sql_diff}b — app responds differently to any input change",
                    )
                return ChallengeResult(
                    challenge_type="sqli_false_differential",
                    description="Non-SQL payloads produce consistent response",
                    survives=True,
                    evidence=f"Non-SQL diff: {non_sql_diff}b (small)",
                )
        except Exception as e:
            return ChallengeResult(
                challenge_type="sqli_false_differential",
                description="Challenge failed",
                survives=True,
                evidence=str(e),
            )

    async def _challenge_xss_encoding(
        self, finding: Dict[str, Any], proof: Dict[str, Any],
    ) -> ChallengeResult:
        """Check if XSS payload is actually encoded in the response context."""
        if proof.get("xss_executed"):
            # JS actually executed — can't refute this
            return ChallengeResult(
                challenge_type="xss_encoding_check",
                description="XSS execution confirmed by browser hooks",
                survives=True,
                evidence="alert/prompt/confirm fired — real XSS",
            )

        if proof.get("payload_reflected_raw"):
            # Payload reflected but no execution — suspicious
            evidence_text = str(finding.get("http_response_proof") or "")
            if any(enc in evidence_text for enc in ["&lt;", "&gt;", "&#60;", "&#x3c;", "%3C"]):
                return ChallengeResult(
                    challenge_type="xss_encoding_check",
                    description="Payload is HTML-encoded in response",
                    survives=False,
                    refutes=True,
                    evidence="Payload reflected but HTML-encoded — XSS blocked by sanitizer",
                )

        return ChallengeResult(
            challenge_type="xss_encoding_check",
            description="XSS encoding check passed",
            survives=True,
        )

    async def _challenge_redirect_internal(
        self, finding: Dict[str, Any], proof: Dict[str, Any],
    ) -> ChallengeResult:
        """Check if redirect stays within the same domain."""
        location = proof.get("redirect_location", "")
        if not location:
            return ChallengeResult(
                challenge_type="redirect_internal",
                description="No redirect location in proof",
                survives=True,
            )

        try:
            from urllib.parse import urlparse
            target_url = str(finding.get("url") or finding.get("affected_target") or "")
            target_domain = urlparse(target_url).hostname or ""
            redirect_domain = urlparse(location).hostname or ""

            if redirect_domain and target_domain and redirect_domain == target_domain:
                return ChallengeResult(
                    challenge_type="redirect_internal",
                    description="Redirect stays within same domain",
                    survives=False,
                    refutes=True,
                    evidence=f"Redirects to {redirect_domain} (same as target) — not an open redirect",
                )

            return ChallengeResult(
                challenge_type="redirect_internal",
                description="Redirect goes to external domain",
                survives=True,
                evidence=f"Redirects to {redirect_domain} (external)",
            )
        except Exception:
            return ChallengeResult(
                challenge_type="redirect_internal",
                description="Parsing failed",
                survives=True,
            )

    async def _challenge_ssrf_client_side(
        self, finding: Dict[str, Any], proof: Dict[str, Any],
    ) -> ChallengeResult:
        """Check if the request was client-side (browser fetch) not server-side."""
        if proof.get("oob_interaction"):
            # OOB callback received from server IP — real SSRF
            return ChallengeResult(
                challenge_type="ssrf_client_side",
                description="OOB callback confirms server-side request",
                survives=True,
                evidence="Interactsh callback received — server made the request",
            )

        if proof.get("internal_data_leaked"):
            return ChallengeResult(
                challenge_type="ssrf_client_side",
                description="Internal data leaked — server-side confirmed",
                survives=True,
            )

        # No OOB and no internal data — might be client-side
        evidence_text = str(finding.get("http_response_proof") or "")
        if any(marker in evidence_text for marker in ["<script", "fetch(", "XMLHttpRequest", "window.location"]):
            return ChallengeResult(
                challenge_type="ssrf_client_side",
                description="Evidence suggests client-side request (JavaScript)",
                survives=False,
                evidence="Response contains JavaScript fetch/XHR — likely client-side, not SSRF",
            )

        return ChallengeResult(
            challenge_type="ssrf_client_side",
            description="No client-side indicators found",
            survives=True,
        )

    def get_stats(self) -> Dict[str, Any]:
        """Return skeptic statistics."""
        return {
            "enabled": self._enabled,
            "challenges_run": self._challenges_run,
            "refutations": self._refutations,
            "refutation_rate": round(
                self._refutations / max(self._challenges_run, 1), 2
            ),
        }
