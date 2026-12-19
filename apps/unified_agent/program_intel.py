"""HackerOne / Bug Bounty Program Intelligence Extractor.

Parses raw program scope text (from HackerOne, Bugcrowd, etc.) into
structured intelligence that agents can use to:
1. Determine auth strategy (create account, use provided creds, none)
2. Respect rate limits specified by the program
3. Identify mobile APIs and API-only endpoints
4. Avoid out-of-scope targets
5. Skip excluded vulnerability types
"""
import json
import logging
import os
import re
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ProgramIntelligence:
    """Structured intelligence extracted from a bug bounty program scope."""

    program_name: str = ""
    platform: str = ""  # "hackerone", "bugcrowd", "intigriti", "custom"

    # Scope
    in_scope_domains: List[str] = field(default_factory=list)
    in_scope_apis: List[str] = field(default_factory=list)
    out_of_scope_domains: List[str] = field(default_factory=list)
    out_of_scope_patterns: List[str] = field(default_factory=list)  # "*.example.com/admin"

    # Auth guidance
    create_account_email: Optional[str] = None  # "handle@wearehackerone.com"
    create_account_instructions: Optional[str] = None
    provided_credentials: Optional[Dict[str, str]] = None  # pre-created creds
    auth_type: str = "none"  # "self_register", "provided", "none"

    # Rate limiting
    rate_limit_guidance: Optional[str] = None  # Raw text from program
    suggested_rpm: int = 30  # Default safe rate

    # Target type classification
    is_mobile_first: bool = False
    mobile_app_urls: List[str] = field(default_factory=list)  # App Store / Play Store
    api_domains: List[str] = field(default_factory=list)

    # Testing restrictions
    no_automated_scanning: bool = False
    no_dos_testing: bool = True  # Almost always true
    restricted_hours: Optional[str] = None
    excluded_vuln_types: List[str] = field(default_factory=list)

    # Additional context
    bounty_range: Optional[str] = None  # "$100-$10,000"
    program_type: str = "bbp"  # "bbp" (bug bounty), "vdp" (disclosure only)
    response_sla: Optional[str] = None  # "We respond within 5 business days"

    def to_json(self, max_bytes: int = 4096) -> str:
        """Serialize to JSON, truncating to max_bytes for env var injection."""
        data = asdict(self)
        result = json.dumps(data, default=str)
        if len(result) > max_bytes:
            # Truncate verbose fields first
            for truncate_field in ["create_account_instructions", "rate_limit_guidance",
                                   "out_of_scope_patterns", "excluded_vuln_types"]:
                if truncate_field in data:
                    data[truncate_field] = None if isinstance(data[truncate_field], str) else []
                result = json.dumps(data, default=str)
                if len(result) <= max_bytes:
                    break
        return result[:max_bytes]

    @classmethod
    def from_json(cls, json_str: str) -> "ProgramIntelligence":
        """Deserialize from JSON."""
        try:
            data = json.loads(json_str)
            return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
        except (json.JSONDecodeError, TypeError) as e:
            logger.warning("Failed to parse ProgramIntelligence JSON: %s", e)
            return cls()


# ── LLM-based extraction prompt ──

PROGRAM_INTEL_EXTRACTION_PROMPT = """You are analyzing a bug bounty program scope document. Extract structured intelligence from the following program text.

Return a JSON object with these fields:

{
  "program_name": "Name of the program/company",
  "platform": "hackerone" or "bugcrowd" or "intigriti" or "custom",
  "in_scope_domains": ["domain1.com", "api.domain1.com"],
  "in_scope_apis": ["api.domain1.com/v1", "graphql.domain1.com"],
  "out_of_scope_domains": ["blog.domain1.com", "status.domain1.com"],
  "out_of_scope_patterns": ["*/admin/*", "*.staging.*"],
  "create_account_email": "email@wearehackerone.com or null if not mentioned",
  "create_account_instructions": "exact instructions for creating test accounts or null",
  "auth_type": "self_register" if they tell you to create an account, "provided" if they give credentials, "none" otherwise,
  "rate_limit_guidance": "exact text about rate limits or null",
  "suggested_rpm": integer requests per minute (default 30 if not specified),
  "is_mobile_first": true if the company is primarily a mobile app,
  "mobile_app_urls": ["play.google.com/store/...", "apps.apple.com/..."],
  "api_domains": ["api.domain1.com"],
  "no_automated_scanning": true if they prohibit automated scanning tools,
  "no_dos_testing": true (almost always),
  "excluded_vuln_types": ["self-xss", "clickjacking", "missing headers"],
  "bounty_range": "$100-$10,000 or null",
  "program_type": "bbp" for bug bounty, "vdp" for disclosure only
}

IMPORTANT:
- If the program says "create an account using your @wearehackerone.com email" → auth_type = "self_register", create_account_email = their suggested email pattern
- If they provide test credentials → auth_type = "provided"
- Extract ALL domains mentioned in scope (both in and out)
- If mobile app links are mentioned, set is_mobile_first = true
- Parse rate limit numbers carefully (e.g., "10 requests per second" = 600 rpm)
- "Do not use automated scanners" → no_automated_scanning = true

Program scope text:
{scope_text}

Return ONLY valid JSON, no markdown or explanation."""


async def extract_program_intelligence(
    scope_text: str,
    llm_provider: Any = None,
) -> ProgramIntelligence:
    """Extract structured program intelligence from raw scope text using LLM.

    Args:
        scope_text: Raw program scope/policy text
        llm_provider: LLM provider instance for reasoning

    Returns:
        ProgramIntelligence with extracted fields
    """
    if not scope_text or not scope_text.strip():
        logger.debug("No scope text provided — returning default ProgramIntelligence")
        return ProgramIntelligence()

    # First try rule-based extraction for common patterns
    intel = _rule_based_extraction(scope_text)

    # If LLM available, enhance with LLM reasoning
    if llm_provider:
        try:
            prompt = PROGRAM_INTEL_EXTRACTION_PROMPT.replace("{scope_text}", scope_text[:8000])
            messages = [{"role": "user", "content": prompt}]

            response = await llm_provider.chat_completion(
                messages=messages,
                temperature=0.1,
                max_tokens=2000,
            )

            content = response.get("content", "") if isinstance(response, dict) else str(response)
            # Extract JSON from response (may be wrapped in markdown)
            json_match = re.search(r'\{[\s\S]*\}', content)
            if json_match:
                data = json.loads(json_match.group())
                llm_intel = ProgramIntelligence(**{
                    k: v for k, v in data.items()
                    if k in ProgramIntelligence.__dataclass_fields__
                })
                # Merge: LLM results override rule-based where non-empty
                intel = _merge_intel(intel, llm_intel)
                logger.info("LLM extracted program intel: %s (auth=%s, domains=%d, apis=%d)",
                           intel.program_name, intel.auth_type,
                           len(intel.in_scope_domains), len(intel.api_domains))
        except Exception as e:
            logger.warning("LLM program intel extraction failed: %s — using rule-based only", e)

    return intel


def _rule_based_extraction(text: str) -> ProgramIntelligence:
    """Fast regex-based extraction of common program scope patterns."""
    intel = ProgramIntelligence()
    text_lower = text.lower()

    # Auth email detection
    email_match = re.search(r'(\w+@wearehackerone\.com)', text, re.IGNORECASE)
    if email_match:
        intel.create_account_email = email_match.group(1)
        intel.auth_type = "self_register"

    # Alternative: "create an account" instructions
    if any(phrase in text_lower for phrase in [
        "create an account", "register an account", "sign up", "create a test account"
    ]):
        if intel.auth_type == "none":
            intel.auth_type = "self_register"

    # Provided credentials detection
    if any(phrase in text_lower for phrase in [
        "test credentials", "use these credentials", "login with", "test account:"
    ]):
        intel.auth_type = "provided"

    # Rate limit detection
    rate_patterns = [
        (r'(\d+)\s*requests?\s*per\s*second', lambda m: int(m.group(1)) * 60),
        (r'(\d+)\s*requests?\s*per\s*minute', lambda m: int(m.group(1))),
        (r'(\d+)\s*req/s', lambda m: int(m.group(1)) * 60),
        (r'(\d+)\s*rpm', lambda m: int(m.group(1))),
        (r'rate\s*limit.*?(\d+)', lambda m: int(m.group(1))),
    ]
    for pattern, extractor in rate_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            intel.suggested_rpm = extractor(match)
            intel.rate_limit_guidance = match.group(0)
            break

    # Mobile app detection
    mobile_patterns = [
        r'(https?://play\.google\.com/store/apps/[^\s]+)',
        r'(https?://apps\.apple\.com/[^\s]+)',
    ]
    for pattern in mobile_patterns:
        matches = re.findall(pattern, text)
        intel.mobile_app_urls.extend(matches)
    if intel.mobile_app_urls:
        intel.is_mobile_first = True

    # Mobile-first keywords
    if any(phrase in text_lower for phrase in [
        "mobile app", "android app", "ios app", "mobile-first", "mobile platform"
    ]):
        intel.is_mobile_first = True

    # API domains
    api_patterns = re.findall(r'(api[\w.-]*\.\w+\.\w+)', text, re.IGNORECASE)
    intel.api_domains = list(set(api_patterns))

    # No automated scanning
    if any(phrase in text_lower for phrase in [
        "no automated", "do not use automated", "manual testing only",
        "no scanners", "no automated tools"
    ]):
        intel.no_automated_scanning = True

    # Excluded vuln types (common exclusions)
    excluded_patterns = [
        "self-xss", "clickjacking", "missing headers", "csrf logout",
        "rate limiting", "brute force", "social engineering", "phishing",
        "missing csp", "missing x-frame", "information disclosure",
        "open redirect", "tab nabbing", "email enumeration",
    ]
    for pattern in excluded_patterns:
        if pattern in text_lower:
            intel.excluded_vuln_types.append(pattern)

    # Domain extraction (*.example.com patterns)
    domain_matches = re.findall(r'(?:\*\.)?([a-zA-Z0-9][-a-zA-Z0-9]*\.[a-zA-Z]{2,}(?:\.[a-zA-Z]{2,})?)', text)
    # Don't add email domains or common non-target domains
    skip_domains = {"wearehackerone.com", "hackerone.com", "bugcrowd.com", "gmail.com",
                    "github.com", "example.com", "google.com"}
    for d in domain_matches:
        d_lower = d.lower()
        if d_lower not in skip_domains and d_lower not in intel.in_scope_domains:
            intel.in_scope_domains.append(d_lower)

    return intel


def _merge_intel(base: ProgramIntelligence, override: ProgramIntelligence) -> ProgramIntelligence:
    """Merge two ProgramIntelligence objects. Override takes precedence for non-empty fields."""
    result = ProgramIntelligence()
    for f in ProgramIntelligence.__dataclass_fields__:
        base_val = getattr(base, f)
        override_val = getattr(override, f)
        # Use override value if it's non-empty/non-default
        if override_val and override_val != getattr(ProgramIntelligence(), f):
            setattr(result, f, override_val)
        elif base_val and base_val != getattr(ProgramIntelligence(), f):
            setattr(result, f, base_val)
    return result
