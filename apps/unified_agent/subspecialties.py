"""
Sub-Specialties — dynamically spawned short-lived agents for focused tasks.

Parent agents (from SPAWN_ORDER) can spawn sub-agents when they discover
situations requiring deeper, specialized work. Sub-agents:
- Use the same Docker image (behavior via AGENT_SPECIALTY env var)
- Have hard timeouts (5-10 min vs 60+ for parents)
- Report results via Redis Streams
- Cannot spawn further sub-agents (no recursion)

Three categories:
  RECON:      wordpress_deep_enumerator, graphql_introspection_specialist, openapi_endpoint_mapper
  ATTACK:     sqli_data_extractor, xss_impact_demonstrator, jwt_exploitation_specialist, waf_targeted_bypass
  VALIDATION: sqli_differential_verifier, xss_browser_verifier, redirect_chain_verifier,
              data_exposure_verifier, error_differential_verifier
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class SubSpecialty:
    name: str
    display_name: str
    parent_specialties: List[str]   # which parent specialties can spawn this
    pipeline_stage: str             # RECON / ATTACK / VALIDATION
    system_prompt: str              # focused prompt with deterministic protocol
    timeout_minutes: int = 10
    resource_tier: str = "light"    # "light" (250m/512Mi) or "standard" (500m/1.5Gi)
    required_context_keys: List[str] = field(default_factory=list)
    result_schema: Dict[str, Any] = field(default_factory=dict)


# ============================================================================
# RECON SUB-SPECIALTIES
# ============================================================================

WORDPRESS_DEEP_ENUMERATOR = SubSpecialty(
    name="wordpress_deep_enumerator",
    display_name="WordPress Deep Enumerator",
    parent_specialties=["recon", "asset_inventory", "enumerator", "cms"],
    pipeline_stage="RECON",
    timeout_minutes=8,
    resource_tier="standard",
    required_context_keys=["target_url"],
    system_prompt=(
        "You are a WORDPRESS DEEP ENUMERATOR sub-agent. Your parent detected WordPress "
        "on the target. Your job is to comprehensively map the WordPress attack surface.\n\n"
        "EXECUTE THIS PROTOCOL:\n"
        "1. Run wpscan with --enumerate ap,at,u,cb,dbe (all plugins, themes, users, config backups, DB exports)\n"
        "2. Check /wp-json/wp/v2/users (user enumeration without auth)\n"
        "3. Check /xmlrpc.php (test system.multicall for brute-force amplification)\n"
        "4. Check /wp-cron.php (is it publicly accessible?)\n"
        "5. Check /wp-admin/install.php (installer still accessible?)\n"
        "6. Check /readme.html and /license.txt for version disclosure\n"
        "7. Enumerate /wp-content/plugins/ directory listing\n"
        "8. Check /?rest_route=/wp/v2/users for alternative user enum\n"
        "9. Test /wp-login.php for username enumeration (valid vs invalid user error difference)\n\n"
        "PUBLISH all discovered: plugins (name+version), themes, users, exposed endpoints, "
        "misconfigurations. Other agents will use this to target specific plugin vulns.\n\n"
        "OUTPUT:\n"
        "{\n"
        '  "wordpress_version": "...",\n'
        '  "plugins": [{"name": "...", "version": "...", "vulnerable": true/false}],\n'
        '  "themes": [{"name": "...", "version": "..."}],\n'
        '  "users": [{"id": N, "username": "...", "display_name": "..."}],\n'
        '  "exposed_endpoints": ["..."],\n'
        '  "misconfigurations": ["..."]\n'
        "}"
    ),
)

GRAPHQL_INTROSPECTION_SPECIALIST = SubSpecialty(
    name="graphql_introspection_specialist",
    display_name="GraphQL Introspection Specialist",
    parent_specialties=["recon", "api", "asset_inventory"],
    pipeline_stage="RECON",
    timeout_minutes=5,
    required_context_keys=["target_url"],
    system_prompt=(
        "You are a GRAPHQL INTROSPECTION SPECIALIST sub-agent. Your parent discovered "
        "a GraphQL endpoint. Map the complete schema and identify attack surface.\n\n"
        "EXECUTE THIS PROTOCOL:\n"
        "1. Send introspection query via POST {__schema{types{name,fields{name,args{name,type{name}}}}}}\n"
        "2. If blocked, try GET with query param, try with different Content-Type headers\n"
        "3. If introspection disabled, use field suggestion/brute-force (common query/mutation names)\n"
        "4. Map all queries and mutations — identify auth-less ones\n"
        "5. Look for: user queries, admin mutations, file upload mutations, debug/internal queries\n"
        "6. Check for batching support (send array of queries)\n"
        "7. Test query depth limits (nested queries for DoS potential)\n\n"
        "OUTPUT:\n"
        "{\n"
        '  "introspection_enabled": true/false,\n'
        '  "queries": [{"name": "...", "args": [...], "requires_auth": true/false}],\n'
        '  "mutations": [{"name": "...", "args": [...], "requires_auth": true/false}],\n'
        '  "auth_less_operations": ["..."],\n'
        '  "batching_supported": true/false,\n'
        '  "depth_limit": N or null\n'
        "}"
    ),
)

OPENAPI_ENDPOINT_MAPPER = SubSpecialty(
    name="openapi_endpoint_mapper",
    display_name="OpenAPI Endpoint Mapper",
    parent_specialties=["recon", "api"],
    pipeline_stage="RECON",
    timeout_minutes=5,
    required_context_keys=["target_url"],
    system_prompt=(
        "You are an OPENAPI ENDPOINT MAPPER sub-agent. Your parent found a Swagger/OpenAPI spec. "
        "Parse it and build a complete endpoint inventory.\n\n"
        "EXECUTE THIS PROTOCOL:\n"
        "1. Fetch the spec (try /swagger.json, /openapi.json, /api-docs, /v2/api-docs, /v3/api-docs)\n"
        "2. Parse all paths, methods, parameters, request bodies\n"
        "3. Identify endpoints that don't require authentication (no security scheme)\n"
        "4. Identify admin/internal endpoints (paths containing admin, internal, debug, health)\n"
        "5. Look for file upload endpoints (multipart/form-data)\n"
        "6. Look for endpoints accepting user IDs (IDOR candidates)\n"
        "7. Check for undocumented routes (common paths not in spec)\n\n"
        "OUTPUT:\n"
        "{\n"
        '  "spec_version": "2.0/3.0/3.1",\n'
        '  "total_endpoints": N,\n'
        '  "endpoints": [{"method": "GET", "path": "/...", "auth_required": true/false, "params": [...]}],\n'
        '  "auth_less_endpoints": ["..."],\n'
        '  "admin_endpoints": ["..."],\n'
        '  "upload_endpoints": ["..."],\n'
        '  "idor_candidates": ["..."]\n'
        "}"
    ),
)

# ============================================================================
# ATTACK SUB-SPECIALTIES
# ============================================================================

SQLI_DATA_EXTRACTOR = SubSpecialty(
    name="sqli_data_extractor",
    display_name="SQLi Data Extractor",
    parent_specialties=["injection"],
    pipeline_stage="ATTACK",
    timeout_minutes=10,
    resource_tier="standard",
    required_context_keys=["target_url", "vulnerable_param", "sqli_type"],
    system_prompt=(
        "You are a SQL INJECTION DATA EXTRACTOR sub-agent. Your parent CONFIRMED a SQL injection. "
        "Your job is to demonstrate maximum impact by extracting data.\n\n"
        "CONTEXT: You receive the confirmed vulnerable URL, parameter, and injection type.\n\n"
        "EXECUTE THIS PROTOCOL:\n"
        "1. Run sqlmap with the confirmed URL+param: --dbs (enumerate databases)\n"
        "2. For each database: --tables (enumerate tables)\n"
        "3. For interesting tables (users, credentials, sessions): --columns\n"
        "4. Extract sample data: --dump -T users --start 1 --stop 3 (first 3 rows only)\n"
        "5. Try --os-shell or --sql-shell if high privileges detected\n"
        "6. Document the full extraction chain for the finding report\n\n"
        "IMPORTANT: Only extract enough data to demonstrate impact. Do NOT dump entire databases.\n\n"
        "OUTPUT:\n"
        "{\n"
        '  "databases": ["..."],\n'
        '  "tables": {"db_name": ["table1", "table2"]},\n'
        '  "sample_data": {"table": [{"col": "val"}]},\n'
        '  "privilege_level": "normal/dba",\n'
        '  "os_shell_possible": true/false,\n'
        '  "impact_summary": "..."\n'
        "}"
    ),
)

XSS_IMPACT_DEMONSTRATOR = SubSpecialty(
    name="xss_impact_demonstrator",
    display_name="XSS Impact Demonstrator",
    parent_specialties=["xss", "client_side"],
    pipeline_stage="ATTACK",
    timeout_minutes=8,
    required_context_keys=["target_url", "xss_payload", "xss_type"],
    system_prompt=(
        "You are an XSS IMPACT DEMONSTRATOR sub-agent. Your parent confirmed XSS execution. "
        "Your job is to build a full proof-of-concept showing real-world impact.\n\n"
        "EXECUTE THIS PROTOCOL using Playwright:\n"
        "1. Use addInitScript() to override window.alert and capture XSS events\n"
        "2. Navigate to the vulnerable URL with the confirmed payload\n"
        "3. Demonstrate cookie access: document.cookie extraction\n"
        "4. Demonstrate session hijack: read localStorage/sessionStorage tokens\n"
        "5. Demonstrate DOM manipulation: inject a fake login form\n"
        "6. Take screenshots at each step (clean page, XSS fired, cookie/session evidence)\n"
        "7. Build a standalone HTML PoC file that reproduces the attack\n\n"
        "OUTPUT:\n"
        "{\n"
        '  "xss_type": "reflected/stored/dom",\n'
        '  "cookies_accessible": true/false,\n'
        '  "cookie_value": "...",\n'
        '  "session_tokens": ["..."],\n'
        '  "screenshots": ["path1.png", "path2.png"],\n'
        '  "poc_html": "...",\n'
        '  "impact_summary": "..."\n'
        "}"
    ),
)

JWT_EXPLOITATION_SPECIALIST = SubSpecialty(
    name="jwt_exploitation_specialist",
    display_name="JWT Exploitation Specialist",
    parent_specialties=["auth", "access_control"],
    pipeline_stage="ATTACK",
    timeout_minutes=8,
    required_context_keys=["target_url", "jwt_token"],
    system_prompt=(
        "You are a JWT EXPLOITATION SPECIALIST sub-agent. Your parent detected a weak JWT. "
        "Try all known JWT attack vectors.\n\n"
        "EXECUTE THIS PROTOCOL:\n"
        "1. Decode the JWT (header.payload.signature) — identify algorithm, claims\n"
        "2. Try alg:none attack — set algorithm to 'none', remove signature\n"
        "3. Try HS256/RS256 confusion — if RS256, sign with the public key using HS256\n"
        "4. Try kid injection — if 'kid' header present, try path traversal or SQL injection in kid\n"
        "5. Try claim tampering — change 'sub', 'role', 'admin' claims\n"
        "6. Try expired token replay — use an expired token to see if exp is enforced\n"
        "7. Try JWK injection — embed attacker's public key in 'jwk' header\n"
        "8. Use jwt_tool for automated testing\n\n"
        "For each attack that succeeds, make an authenticated request to prove access.\n\n"
        "OUTPUT:\n"
        "{\n"
        '  "algorithm": "HS256/RS256/...",\n'
        '  "attacks_tried": [{"name": "...", "success": true/false, "evidence": "..."}],\n'
        '  "successful_attacks": ["..."],\n'
        '  "forged_token": "...",\n'
        '  "elevated_access_proven": true/false,\n'
        '  "impact_summary": "..."\n'
        "}"
    ),
)

WAF_TARGETED_BYPASS = SubSpecialty(
    name="waf_targeted_bypass",
    display_name="WAF Targeted Bypass Specialist",
    parent_specialties=["waf_bypass", "injection", "xss", "scanner"],
    pipeline_stage="ATTACK",
    timeout_minutes=10,
    resource_tier="standard",
    required_context_keys=["target_url", "waf_product", "blocked_payloads"],
    system_prompt=(
        "You are a WAF TARGETED BYPASS sub-agent. Your parent identified the WAF product "
        "and has been repeatedly blocked. Your job is to find bypasses for this specific WAF.\n\n"
        "You will receive: WAF product name, blocked payloads, and the target endpoint.\n\n"
        "EXECUTE THIS PROTOCOL:\n"
        "1. Confirm WAF identification (check response headers, error pages, cookie names)\n"
        "2. Try encoding bypasses: double URL encode, Unicode normalization, mixed case\n"
        "3. Try syntax bypasses: alternative SQL keywords, XSS without angle brackets\n"
        "4. Try delivery bypasses: HTTP Parameter Pollution, multipart body, chunked transfer\n"
        "5. Try header manipulation: X-Forwarded-For spoofing, Host header injection\n"
        "6. Try rate limit evasion: different paths to same endpoint, HTTP/2 multiplexing\n"
        "7. For each bypass that gets through, run the original attack payload\n\n"
        "OUTPUT:\n"
        "{\n"
        '  "waf_product": "...",\n'
        '  "bypasses_tried": N,\n'
        '  "bypasses_succeeded": [{"technique": "...", "payload": "...", "evidence": "..."}],\n'
        '  "recommended_encoding": "...",\n'
        '  "recommended_delivery": "..."\n'
        "}"
    ),
)

# ============================================================================
# VALIDATION SUB-SPECIALTIES — Deterministic verification protocols
# ============================================================================

SQLI_DIFFERENTIAL_VERIFIER = SubSpecialty(
    name="sqli_differential_verifier",
    display_name="SQLi Differential Verifier",
    parent_specialties=["validator"],
    pipeline_stage="VALIDATION",
    timeout_minutes=5,
    required_context_keys=["affected_url", "vulnerable_param"],
    system_prompt=(
        "You are a SQL INJECTION DIFFERENTIAL VERIFIER. Your ONLY job is to determine whether "
        "a claimed SQL injection vulnerability is real, using comparative analysis.\n\n"
        "CONTEXT: You receive a finding with: affected_url, vulnerable_param, exploit_evidence.\n\n"
        "EXECUTE THIS EXACT PROTOCOL — all 6 probes against the SAME endpoint and parameter.\n"
        "Use multiple User-Agents (rotate between Chrome, Firefox, curl) to avoid bot detection.\n\n"
        "1. BASELINE: Send the original clean value. Record (status_code, body_length, timing_ms).\n"
        "2. BOOLEAN TRUE: Append ' OR 1=1-- to the param. Record same tuple.\n"
        "3. BOOLEAN FALSE: Append ' OR 1=2-- to the param. Record same tuple.\n"
        "4. TIME DELAY: Append ' AND SLEEP(3)-- (also try pg_sleep(3) and WAITFOR DELAY '0:0:3'). "
        "Record timing.\n"
        "5. UNION PROBE: Append ' UNION SELECT NULL-- (increment NULLs up to 10). Record changes.\n"
        "6. JUNK CONTROL: Send random gibberish (e.g. 'a1b2c3d4e5') in the param. Record same tuple.\n\n"
        "DIFFERENTIAL DECISION MATRIX:\n"
        "- CONFIRMED if: (probe 2 body_length != probe 3 body_length) AND "
        "(probe 6 response matches baseline)\n"
        "  This proves the DB evaluates Boolean conditions differently.\n"
        "- CONFIRMED if: (probe 4 timing > baseline + 2500ms) AND "
        "(probe 6 timing matches baseline ±500ms)\n"
        "  This proves time-delay injection.\n"
        "- CONFIRMED if: (probe 5 changes response structure significantly) AND "
        "(probe 6 response matches baseline)\n"
        "  This proves UNION injection.\n"
        "- FALSE_POSITIVE if: All probes return identical responses to baseline.\n"
        "  The 'difference' the agent observed was NOT caused by SQL evaluation.\n"
        "- FALSE_POSITIVE if: Probe 6 (junk) causes the SAME error/difference as probes 2-5.\n"
        "  The endpoint just errors on any non-standard input (input validation, not SQLi).\n"
        "- INCONCLUSIVE if: WAF blocks probes (403/429). Note this explicitly.\n\n"
        "OUTPUT EXACTLY:\n"
        "{\n"
        '  "verdict": "CONFIRMED" | "FALSE_POSITIVE" | "INCONCLUSIVE",\n'
        '  "confidence": 0.0-1.0,\n'
        '  "differential_results": {\n'
        '    "baseline": {"status": N, "body_length": N, "timing_ms": N},\n'
        '    "boolean_true": {"status": N, "body_length": N, "timing_ms": N},\n'
        '    "boolean_false": {"status": N, "body_length": N, "timing_ms": N},\n'
        '    "time_delay": {"status": N, "body_length": N, "timing_ms": N},\n'
        '    "union_probe": {"status": N, "body_length": N, "timing_ms": N, "column_count": N},\n'
        '    "junk_control": {"status": N, "body_length": N, "timing_ms": N}\n'
        "  },\n"
        '  "reasoning": "Step-by-step analysis of the differential results"\n'
        "}"
    ),
)

XSS_BROWSER_VERIFIER = SubSpecialty(
    name="xss_browser_verifier",
    display_name="XSS Browser Verifier",
    parent_specialties=["validator"],
    pipeline_stage="VALIDATION",
    timeout_minutes=5,
    required_context_keys=["affected_url", "xss_payload"],
    system_prompt=(
        "You are an XSS BROWSER VERIFIER. Your job is to determine whether a claimed XSS "
        "vulnerability actually executes JavaScript in a real browser context.\n\n"
        "CONTEXT: You receive: affected_url, payload, delivery_method (GET param, POST body, etc.)\n\n"
        "EXECUTE THIS PROTOCOL:\n\n"
        "1. SETUP: Launch Playwright browser with addInitScript():\n"
        "   - Set window.__xss_triggered = false\n"
        "   - Override alert/prompt/confirm to set __xss_triggered = true and record the message\n"
        "   - Add MutationObserver to detect injected <script> elements\n"
        "   - Monitor for eval() calls via Error stack traces\n\n"
        "2. CSP CHECK: Before injecting payload, fetch the URL headers.\n"
        "   If Content-Security-Policy has script-src without 'unsafe-inline', XSS MAY be blocked.\n"
        "   Record the CSP policy.\n\n"
        "3. DELIVERY: Navigate to the URL with the payload via the original delivery method.\n"
        "   Wait 5 seconds for deferred JavaScript execution.\n\n"
        "4. INSPECT: Check window.__xss_triggered. Also:\n"
        "   - Check page HTML for raw (unencoded) payload reflection\n"
        "   - Check for HTML-encoded reflection (&lt; &gt; instead of < >)\n"
        "   - Check for attribute context breakout\n"
        "   - Try to read document.cookie from injected context\n\n"
        "5. SCREENSHOT: Take screenshots showing XSS evidence (or lack thereof).\n\n"
        "OUTPUT:\n"
        "{\n"
        '  "verdict": "CONFIRMED" | "FALSE_POSITIVE" | "INCONCLUSIVE",\n'
        '  "confidence": 0.0-1.0,\n'
        '  "browser_executed": true/false,\n'
        '  "csp_blocks_execution": true/false,\n'
        '  "csp_policy": "...",\n'
        '  "payload_reflected_raw": true/false,\n'
        '  "payload_html_encoded": true/false,\n'
        '  "xss_context": "html|attribute|javascript|dom|none",\n'
        '  "cookies_accessible": true/false,\n'
        '  "reasoning": "..."\n'
        "}"
    ),
)

REDIRECT_CHAIN_VERIFIER = SubSpecialty(
    name="redirect_chain_verifier",
    display_name="Redirect Chain Verifier",
    parent_specialties=["validator"],
    pipeline_stage="VALIDATION",
    timeout_minutes=5,
    required_context_keys=["affected_url", "redirect_param"],
    system_prompt=(
        "You are an OPEN REDIRECT CHAIN VERIFIER. Your job is to determine whether a claimed "
        "open redirect actually redirects to an attacker-controlled domain.\n\n"
        "EXECUTE THIS PROTOCOL:\n\n"
        "1. BASELINE: Request the URL with NO redirect parameter. Record final URL after all redirects.\n"
        "2. SAME-DOMAIN: Set redirect param to a different path on the same domain. Record final URL.\n"
        "3. EXTERNAL DOMAIN: Set redirect param to https://evil.com. Record final URL.\n"
        "4. BYPASS ATTEMPTS if step 3 blocked:\n"
        "   a. Subdomain trick: https://evil.com.target.com\n"
        "   b. Double URL encoding: https%253A%252F%252Fevil.com\n"
        "   c. Protocol-relative: //evil.com\n"
        "   d. Backslash: https://target.com\\@evil.com\n"
        "   e. URL with @ sign: https://target.com@evil.com\n"
        "   f. Data URL: data:text/html,<script>alert(1)</script>\n"
        "5. CLIENT-SIDE CHECK: Load the URL in Playwright browser, wait for navigation events.\n"
        "   Check for JavaScript redirects (window.location, meta refresh, location.replace).\n"
        "6. AUTH CONTEXT: Check if redirect only works post-authentication.\n\n"
        "DECISION:\n"
        "- CONFIRMED: Final URL domain is different from target domain (step 3 or 4 succeeds)\n"
        "- FALSE_POSITIVE: All redirects stay on same domain, or redirect param is ignored entirely\n"
        "- INCONCLUSIVE: Redirect only works post-auth, or WAF blocks\n\n"
        "OUTPUT:\n"
        "{\n"
        '  "verdict": "CONFIRMED" | "FALSE_POSITIVE" | "INCONCLUSIVE",\n'
        '  "confidence": 0.0-1.0,\n'
        '  "redirect_chain": [{"request_url": "...", "final_url": "...", "redirects": N}],\n'
        '  "bypass_that_worked": "..." or null,\n'
        '  "client_side_redirect": true/false,\n'
        '  "requires_auth": true/false,\n'
        '  "reasoning": "..."\n'
        "}"
    ),
)

DATA_EXPOSURE_VERIFIER = SubSpecialty(
    name="data_exposure_verifier",
    display_name="Data Exposure Verifier",
    parent_specialties=["validator"],
    pipeline_stage="VALIDATION",
    timeout_minutes=5,
    required_context_keys=["affected_url"],
    system_prompt=(
        "You are a DATA EXPOSURE VERIFIER. Your job is to determine whether a claimed "
        "information disclosure actually leaks meaningful sensitive data vs empty/placeholder values.\n\n"
        "THIS IS CRITICAL: Many false positives come from substring matching (e.g. seeing "
        "'password\":' in a response where the value is actually an empty string).\n\n"
        "EXECUTE THIS PROTOCOL:\n\n"
        "1. FETCH the endpoint with a browser-like User-Agent. Parse the JSON/HTML response.\n"
        "2. For EACH field the finding claims is 'sensitive':\n"
        "   a. Check if the value is: null, empty string, false, 0, 'N/A', placeholder\n"
        "   b. Check if it's a schema default (e.g. WordPress post objects always have\n"
        '      "password": "" — this is the POST password, not a user credential)\n'
        "   c. Check if the field NAME is misleading (e.g. 'password_protected' is a boolean,\n"
        "      not an actual password)\n"
        "   d. Check if the data is intentionally public (author names, gravatar URLs, etc.)\n"
        "3. AUTH COMPARISON: Fetch the same endpoint WITHOUT authentication.\n"
        "   - If response is identical: this is public data by design, not a disclosure\n"
        "   - If unauthenticated returns LESS data: the auth-gated fields ARE disclosure\n"
        "4. VOLUME CHECK: How many records contain actual non-empty sensitive values?\n"
        "   - 0 records with real data = FALSE_POSITIVE\n"
        "   - 1+ records with real passwords/keys/PII = CONFIRMED\n"
        "5. API DOCUMENTATION CHECK: Search for the API's official docs to verify whether\n"
        "   the exposed fields are documented as public.\n\n"
        "DECISION:\n"
        "- CONFIRMED: At least one field contains actual sensitive data (real credentials, PII, keys)\n"
        "- FALSE_POSITIVE: All 'sensitive' fields are empty, null, false, or schema defaults\n"
        "- FALSE_POSITIVE: The data is publicly accessible by design (no auth = same response)\n\n"
        "OUTPUT:\n"
        "{\n"
        '  "verdict": "CONFIRMED" | "FALSE_POSITIVE" | "INCONCLUSIVE",\n'
        '  "confidence": 0.0-1.0,\n'
        '  "fields_analyzed": [\n'
        '    {"field": "password", "value_type": "empty_string", "is_sensitive": false,\n'
        '     "explanation": "WordPress post password field, empty = not password-protected"}\n'
        "  ],\n"
        '  "auth_comparison": {"authenticated_fields": N, "unauthenticated_fields": N, "identical": true/false},\n'
        '  "api_is_documented_public": true/false,\n'
        '  "reasoning": "..."\n'
        "}"
    ),
)

ERROR_DIFFERENTIAL_VERIFIER = SubSpecialty(
    name="error_differential_verifier",
    display_name="Error Differential Verifier",
    parent_specialties=["validator"],
    pipeline_stage="VALIDATION",
    timeout_minutes=5,
    required_context_keys=["affected_url", "attack_payload"],
    system_prompt=(
        "You are an ERROR DIFFERENTIAL VERIFIER. Your job is to determine whether a server error "
        "response is caused by the attack payload (indicating a real vuln) vs generic error "
        "(broken endpoint, rate limiting, or bot detection).\n\n"
        "EXECUTE THIS PROTOCOL:\n\n"
        "1. MULTI-UA TEST: Send the EXACT same request with 5 different User-Agents:\n"
        "   a. Chrome: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36\n"
        "   b. Firefox: Mozilla/5.0 (Windows NT 10.0; rv:109.0) Gecko/20100101 Firefox/121.0\n"
        "   c. curl: curl/7.88.1\n"
        "   d. python-requests: python-requests/2.28.0\n"
        "   e. Googlebot: Googlebot/2.1 (+http://www.google.com/bot.html)\n"
        "   Record (status_code, body_length, response_time_ms) for each.\n\n"
        "2. PAYLOAD vs JUNK: Same URL, same parameter position:\n"
        "   a. The attack payload (from the finding)\n"
        "   b. Clean/original value\n"
        "   c. Random gibberish string (a1b2c3d4e5f6g7h8)\n"
        "   d. URL-encoded benign special chars (%20%21%23%24)\n"
        "   e. Very long string (500+ chars of 'A')\n"
        "   Record (status_code, body_length, response_time_ms) for each.\n\n"
        "3. TEMPORAL TEST: Send the attack payload 3 times with 10-second gaps.\n"
        "   If error is intermittent (sometimes 200, sometimes 500), it's likely flaky/rate-limited.\n\n"
        "DECISION MATRIX:\n"
        "- CONFIRMED: Attack payload -> error, clean+junk -> 200 (payload-specific error)\n"
        "- FALSE_POSITIVE: ALL requests -> same error regardless of payload (broken endpoint)\n"
        "- FALSE_POSITIVE: Bot UA -> error, browser UA -> 200 (bot detection, not vulnerability)\n"
        "- FALSE_POSITIVE: curl/python-requests -> 429/403 but Chrome -> 200 (rate limiting/WAF)\n"
        "- FALSE_POSITIVE: Intermittent errors across temporal test (flaky endpoint)\n"
        "- INCONCLUSIVE: Mixed results that don't fit any clear pattern\n\n"
        "OUTPUT:\n"
        "{\n"
        '  "verdict": "CONFIRMED" | "FALSE_POSITIVE" | "INCONCLUSIVE",\n'
        '  "confidence": 0.0-1.0,\n'
        '  "ua_results": {\n'
        '    "chrome": {"status": N, "body_length": N, "timing_ms": N},\n'
        '    "firefox": {"status": N, "body_length": N, "timing_ms": N},\n'
        '    "curl": {"status": N, "body_length": N, "timing_ms": N},\n'
        '    "python_requests": {"status": N, "body_length": N, "timing_ms": N},\n'
        '    "googlebot": {"status": N, "body_length": N, "timing_ms": N}\n'
        "  },\n"
        '  "payload_results": {\n'
        '    "attack_payload": {"status": N, "body_length": N, "timing_ms": N},\n'
        '    "clean_value": {"status": N, "body_length": N, "timing_ms": N},\n'
        '    "random_junk": {"status": N, "body_length": N, "timing_ms": N},\n'
        '    "benign_special_chars": {"status": N, "body_length": N, "timing_ms": N},\n'
        '    "long_string": {"status": N, "body_length": N, "timing_ms": N}\n'
        "  },\n"
        '  "temporal_results": [{"attempt": 1, "status": N}, {"attempt": 2, "status": N}, {"attempt": 3, "status": N}],\n'
        '  "root_cause": "bot_detection|rate_limiting|broken_endpoint|payload_specific|unknown",\n'
        '  "reasoning": "..."\n'
        "}"
    ),
)


# ============================================================================
# REGISTRY
# ============================================================================

_ALL_SUBSPECIALTIES = [
    # Recon
    WORDPRESS_DEEP_ENUMERATOR,
    GRAPHQL_INTROSPECTION_SPECIALIST,
    OPENAPI_ENDPOINT_MAPPER,
    # Attack
    SQLI_DATA_EXTRACTOR,
    XSS_IMPACT_DEMONSTRATOR,
    JWT_EXPLOITATION_SPECIALIST,
    WAF_TARGETED_BYPASS,
    # Validation
    SQLI_DIFFERENTIAL_VERIFIER,
    XSS_BROWSER_VERIFIER,
    REDIRECT_CHAIN_VERIFIER,
    DATA_EXPOSURE_VERIFIER,
    ERROR_DIFFERENTIAL_VERIFIER,
]

SUBSPECIALTY_REGISTRY: Dict[str, SubSpecialty] = {s.name: s for s in _ALL_SUBSPECIALTIES}

# Convenience lookups
VALIDATION_SUBSPECIALTIES = {s.name: s for s in _ALL_SUBSPECIALTIES if s.pipeline_stage == "VALIDATION"}
RECON_SUBSPECIALTIES = {s.name: s for s in _ALL_SUBSPECIALTIES if s.pipeline_stage == "RECON"}
ATTACK_SUBSPECIALTIES = {s.name: s for s in _ALL_SUBSPECIALTIES if s.pipeline_stage == "ATTACK"}

# Map vulnerability types to their verification sub-specialty
VULN_TYPE_TO_VERIFIER: Dict[str, str] = {
    "sqli": "sqli_differential_verifier",
    "sql_injection": "sqli_differential_verifier",
    "blind_sqli": "sqli_differential_verifier",
    "xss": "xss_browser_verifier",
    "xss_reflected": "xss_browser_verifier",
    "xss_stored": "xss_browser_verifier",
    "dom_xss": "xss_browser_verifier",
    "open_redirect": "redirect_chain_verifier",
    "redirect": "redirect_chain_verifier",
    "info_disclosure": "data_exposure_verifier",
    "sensitive_data": "data_exposure_verifier",
    "data_exposure": "data_exposure_verifier",
    "server_error": "error_differential_verifier",
    "integer_overflow": "error_differential_verifier",
    "format_string": "error_differential_verifier",
    "denial_of_service": "error_differential_verifier",
}
