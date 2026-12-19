"""
Reflection Prompts — LLM prompt templates for the Reflection Engine.

Each failure class has a specialized guidance section that helps the LLM
generate appropriate alternative approaches. The main template is kept
compact (~1300 tokens) to fit within the 32K context window alongside
the agent's existing conversation history.

WAF-specific guidance is selected based on the fingerprinted WAF product
(via waf_fingerprinter.py) for targeted bypass strategies.
"""

# ── WAF-specific bypass strategies (selected based on wafw00f fingerprint) ──

WAF_SPECIFIC_GUIDANCE = {
    "cloudflare": """CLOUDFLARE-SPECIFIC BYPASSES:
- Cloudflare blocks common XSS tags — use event handlers on existing elements: <details open ontoggle=alert(1)>
- Double URL-encode payloads: %253Cscript%253E bypasses single-decode rules
- Use Unicode encoding: \\u003cscript\\u003e for XSS, CHAR() for SQLi
- Try JSON content-type: Cloudflare may not inspect application/json as aggressively
- Path normalization tricks: /./path, //path, /path;extension
- X-Forwarded-For header may affect rate limit tracking (try 127.0.0.1)
- Cloudflare Workers can have different WAF rules than the main site""",

    "modsecurity": """MODSECURITY (OWASP CRS) BYPASSES:
- MySQL versioned comments: /*!50000SELECT*/ bypass keyword detection
- Case randomization: sElEcT, UnIoN — CRS rules are often case-sensitive
- Comment injection: SEL/**/ECT, UN/**/ION breaks keyword matching
- HPP (HTTP Parameter Pollution): split payload across duplicate parameters
- Overlong UTF-8 encoding: %C0%AF for / (slash)
- Integer encoding: replace 1 with 0x01, 2-1, or CONV('a',16,2)
- Whitespace alternatives: %09 (tab), %0a (newline), /**/ (comment) instead of space
- CRS paranoia level matters: PL1 is lax, PL4 blocks aggressively — test which level""",

    "aws waf": """AWS WAF BYPASSES:
- AWS WAF doesn't natively parse JSON in SQL detection rules — try JSON-formatted payloads
- Unicode escape sequences in request body often bypass string matching
- Chunked transfer encoding: split payload across HTTP chunks
- AWS WAF has separate rule groups — identify which rule group is blocking (SQLi vs XSS vs generic)
- Test with multipart/form-data instead of application/x-www-form-urlencoded
- Try HTTP method switching: some AWS WAF rules only apply to GET or POST, not PUT/PATCH
- IP-based rate limiting can be evaded with X-Forwarded-For header injection""",

    "akamai": """AKAMAI KONA BYPASSES:
- Double URL-encoding and mixed-case keywords
- Use lesser-known HTML event handlers: onpointerenter, onanimationend, ontransitionend
- String concatenation in SQLi: CONCAT(0x73656C656374) instead of 'select'
- HPP to split payloads: param=SEL&param=ECT (ASP.NET concatenates with comma)
- Try non-standard HTTP methods: PATCH, OPTIONS (may bypass method-specific rules)
- Akamai inspects cookies — avoid payloads in Cookie header
- Content-Type confusion: send as text/plain with SQL/XSS payload""",

    "imperva": """IMPERVA/INCAPSULA BYPASSES:
- Imperva uses ML-based detection — test with novel payload structures
- NULL byte injection: %00 before payload can terminate string matching
- Unicode normalization attacks: use full-width characters (ＳＥＬＥＣＴsq for SELECT)
- Apostrophe alternatives: %27, %bf%27 (GBK encoding), %EF%BC%87 (full-width)
- Imperva rate limits are per-IP — X-Forwarded-For rotation helps
- Try WebSocket upgrade: Imperva may not inspect WebSocket frames as aggressively
- JSON content-type with nested objects can bypass parameter inspection""",

    "sucuri": """SUCURI BYPASSES:
- Sucuri uses pattern matching — comment insertion (/**/) breaks keywords
- Case randomization is effective: sElEcT, uNiOn
- Double encoding works well: %2527 → %27 → '
- Try alternate whitespace: %09, %0b, %0c instead of spaces
- Sucuri has known bypass for UNION-based SQLi with /**/ comments
- Test with HTTP/1.0 instead of HTTP/1.1 (different parsing)""",

    "f5 big-ip": """F5 BIG-IP ASM BYPASSES:
- F5 ASM uses positive security model — test endpoints not in the learned policy
- Parameter name manipulation: f5 may only enforce rules on known parameter names
- Try adding extra parameters that aren't in the security policy
- MSSQL-specific whitespace alternatives: %01-%20 all work as whitespace in MSSQL
- Content-Type switching between urlencoded and multipart/form-data
- F5 ASM learning mode may be enabled — send benign requests first to train the policy""",

    "barracuda": """BARRACUDA WAF BYPASSES:
- Space-to-comment substitution (/**/): effective against Barracuda keyword detection
- Unicode encoding for special characters
- Case randomization: Barracuda rules are often case-specific
- Try HTTP/2 with binary headers — Barracuda may not parse H2 as thoroughly
- Chunked encoding with extensions: chunk-ext fields after size can confuse the parser""",

    "fortinet": """FORTINET FORTIWEB BYPASSES:
- Character encoding attacks: URL-encode special characters multiple times
- Comment-based SQL injection: /*!UNION*/ /*!SELECT*/
- FortiWeb inspects limited body size — try padding payload deep in request body
- HTTP method override: X-HTTP-Method-Override header may bypass method-specific rules
- Try submitting payload in lesser-inspected headers (Referer, X-Custom-*)""",
}

# ── Failure-class-specific guidance ──

GUIDANCE_BY_FAILURE_CLASS = {
    "WAF_BLOCK": """The target has a Web Application Firewall that blocked your request.
Common bypass strategies:
- Encoding variations: double URL-encode, Unicode normalization, HTML entities, mixed case
- HTTP method switching: try POST instead of GET, or use less common methods (PUT, PATCH)
- Header manipulation: add X-Forwarded-For, X-Original-URL, or Content-Type variations
- Chunk transfer encoding to split payloads across HTTP chunks
- JSON parameter pollution on REST/GraphQL endpoints
- Content-Type switching: try multipart/form-data, application/json, text/plain
- Path traversal variations: //path, /./path, /path;.js
- Protocol-level: multipart boundary mutations, missing closing boundaries""",

    "RATE_LIMIT": """The target is rate limiting your requests.
Adaptation strategies:
- Slow down: add deliberate delays (2-5 seconds) between requests
- Target different endpoints that may have separate rate limits
- Use HEAD requests instead of GET for probing (lower rate limit impact)
- Vary User-Agent and other fingerprinting headers between attempts
- Try X-Forwarded-For header rotation with random IPs
- HTTP method switching: rate limits may be per-method
- Endpoint case variation: /api/Login vs /api/login may have separate counters
- GraphQL aliasing: send multiple operations in one request""",

    "SANITIZATION": """The target is sanitizing your input — payloads are reflected but neutralized.
Bypass strategies:
- Try alternative encodings: Unicode, hex, octal representations
- Use nested/recursive payloads that survive single-pass sanitization
- Try different injection contexts: attribute injection vs tag injection
- Use mutation XSS techniques (mXSS) that exploit parser differences
- Try DOM-based techniques that don't require server-side reflection
- Use polyglot payloads that work across multiple contexts
- Test for second-order injection (store payload, trigger later)""",

    "AUTH_BARRIER": """Authentication or authorization is blocking access.
Bypass strategies:
- Test for authentication bypass: default credentials, blank passwords
- Check for IDOR by manipulating resource IDs in authenticated endpoints
- Look for API endpoints that may not enforce auth (path traversal)
- Try JWT manipulation: algorithm confusion, none algorithm, expired token reuse
- Check for session fixation or predictable session tokens
- Try parameter-based auth bypass: adding admin=true, role=admin parameters
- Look for GraphQL introspection endpoints (often unauthenticated)""",

    "HARDENING": """Security hardening mechanisms are blocking the technique.
Adaptation strategies:
- For CSP: look for CSP bypass via allowed domains, JSONP endpoints, or unsafe-eval
- For X-Frame-Options: try click-jacking alternatives or test subdomain framing
- For CORS: check for misconfigured allow-origin or null origin bypass
- Target a different vulnerability class that isn't affected by the hardening
- Look for older API versions that may lack the security headers
- Test subdomains or alternative endpoints with weaker hardening""",

    "INCORRECT_ASSUMPTION": """The technique was based on wrong assumptions about the target.
Adaptation strategies:
- Re-evaluate the target technology stack before retrying
- If 404: try alternative endpoint paths or API versions
- If 405: switch HTTP methods (GET↔POST, add PUT/PATCH/DELETE)
- Check if the API uses GraphQL instead of REST (or vice versa)
- Look for API documentation endpoints: /swagger, /api-docs, /graphql
- Try content-type negotiation: application/json vs application/x-www-form-urlencoded""",

    "TOOL_ERROR": """The security tool encountered an execution error.
Adaptation strategies:
- Switch to an alternative tool that provides similar functionality
- Adjust tool parameters: reduce thread count, increase timeouts
- Try a browser-based approach instead of CLI tool
- If DNS failed: try direct IP access instead of hostname
- If permission error: try with different file paths or reduced scope""",

    "TIMEOUT": """The action timed out.
Adaptation strategies:
- Reduce the scope of the scan (fewer paths, specific endpoints)
- Increase timeout parameters if available
- Switch to a lighter/faster tool for the same purpose
- Try targeting a specific endpoint instead of broad scanning
- Use a browser-based approach for targeted testing""",

    "UNKNOWN": """The failure reason is unclear.
Adaptation strategies:
- Try a completely different approach (browser vs CLI, different tool)
- Target a different endpoint on the same domain
- Gather more reconnaissance data before attacking
- Try a simpler, more reliable technique first""",
}


# ── Main reflection prompt template ──

REFLECTION_SYSTEM_PROMPT = """You are an expert penetration tester analyzing why a security testing technique failed and proposing alternatives.

You MUST respond with valid JSON containing exactly 3 alternative approaches. Each alternative MUST be different from the original and from each other.

CRITICAL RULES:
- All targets must be within the authorized scope
- Never suggest destructive actions (data deletion, DoS, service disruption)
- Every alternative must be technically specific and actionable
- Rank alternatives by likelihood of success (highest first)"""


REFLECTION_USER_TEMPLATE = """FAILED ACTION:
- Type: {action_type}
- Target: {target_url}
- Endpoint: {target_endpoint}
- Command: {command_id}
- Parameters: {parameters}

FAILURE CLASSIFICATION: {failure_class}
EVIDENCE: {failure_signals}
HTTP Status: {http_status}
Response Preview: {response_preview}

{failure_guidance}

{waf_specific_guidance}

PRIOR ATTEMPTS ON THIS ENDPOINT ({prior_count} total):
{prior_attempts}

{bypass_context}

AUTHORIZED SCOPE: {scope_domains}

Generate exactly 3 alternative approaches. Respond ONLY with this JSON:
{{
  "alternatives": [
    {{
      "action_type": "browser|cli_tool",
      "target": "<target URL or command_id>",
      "params": {{"goal": "<specific goal>", ...extra params}},
      "reasoning": "<why this bypasses the identified defense>",
      "confidence": <0.0-1.0>
    }}
  ]
}}"""


def build_reflection_prompt(
    etr_data: dict,
    failure_class: str,
    failure_signals: dict,
    prior_attempts: list,
    known_bypasses: list,
    scope_domains: list,
    waf_type: str = None,
) -> tuple:
    """Build the reflection prompt from ETR data and context.

    Args:
        waf_type: Fingerprinted WAF product name (e.g. "Cloudflare", "ModSecurity").
            When provided and failure_class is WAF_BLOCK, adds WAF-specific bypass guidance.

    Returns:
        Tuple of (system_prompt, user_prompt)
    """
    # Format prior attempts
    if prior_attempts:
        prior_lines = []
        for i, prior in enumerate(prior_attempts[-5:], 1):
            status = "SUCCESS" if prior.get("success") else prior.get("failure_class", "FAILED")
            prior_lines.append(
                f"  {i}. [{status}] {prior.get('action_type', '?')} -> "
                f"{prior.get('command_id') or prior.get('target_url', '?')[:60]}"
            )
        prior_str = "\n".join(prior_lines)
    else:
        prior_str = "  (no prior attempts)"

    # Format bypass context
    if known_bypasses:
        bypass_lines = ["KNOWN WORKING BYPASSES (from other agents):"]
        for bypass in known_bypasses[:3]:
            bypass_lines.append(
                f"  - {bypass.get('failure_class_bypassed', '?')} bypassed using "
                f"{bypass.get('action_type', '?')}: {bypass.get('reasoning', '')[:100]}"
            )
        bypass_str = "\n".join(bypass_lines)
    else:
        bypass_str = ""

    # Get failure-specific guidance
    guidance = GUIDANCE_BY_FAILURE_CLASS.get(failure_class, GUIDANCE_BY_FAILURE_CLASS["UNKNOWN"])
    guidance_section = f"FAILURE-SPECIFIC GUIDANCE:\n{guidance}"

    # Get WAF-specific guidance if WAF was fingerprinted and this is a WAF_BLOCK
    waf_guidance_section = ""
    if waf_type and failure_class == "WAF_BLOCK":
        waf_lower = waf_type.lower()
        for key, waf_guidance in WAF_SPECIFIC_GUIDANCE.items():
            if key in waf_lower:
                waf_guidance_section = f"IDENTIFIED WAF: {waf_type}\n{waf_guidance}"
                break
        if not waf_guidance_section:
            waf_guidance_section = f"IDENTIFIED WAF: {waf_type} (no vendor-specific guidance — use generic techniques)"

    user_prompt = REFLECTION_USER_TEMPLATE.format(
        action_type=etr_data.get("action_type", ""),
        target_url=etr_data.get("target_url", ""),
        target_endpoint=etr_data.get("target_endpoint", ""),
        command_id=etr_data.get("command_id", "N/A"),
        parameters=str(etr_data.get("parameters", {}))[:200],
        failure_class=failure_class,
        failure_signals=str(failure_signals)[:300],
        http_status=etr_data.get("http_status", "N/A"),
        response_preview=(etr_data.get("response_body_preview", "") or "")[:200],
        failure_guidance=guidance_section,
        waf_specific_guidance=waf_guidance_section,
        prior_count=len(prior_attempts),
        prior_attempts=prior_str,
        bypass_context=bypass_str,
        scope_domains=", ".join(scope_domains) if scope_domains else "all",
    )

    return REFLECTION_SYSTEM_PROMPT, user_prompt
