"""
Hypothesis Worker — tests a single vulnerability hypothesis, then exits.

Short-lived pod (5-10 min). Receives hypothesis via Redis context.
Creates an AutonomousHybridAgent for browser + CLI tool access.
Tests the hypothesis, evaluates the verdict via LLM, and publishes
result to Redis Stream for the coordinator to consume.

Modeled on sub_agent_entrypoint.py — same Redis context / result pattern.

Env vars:
  RUN_ID                        - Required
  WORKER_ID                     - Unique ID for this worker instance
  HYPOTHESIS_CONTEXT_REF        - Redis key where coordinator stored hypothesis + scope
  WORKER_TIMEOUT_MINUTES        - Hard timeout (default: 8)
  REDIS_URL                     - Redis URL
  CONTROL_PLANE_INTERNAL_URL    - API base URL
  INTERNAL_SERVICE_TOKEN        - Auth token

Usage: python -m apps.unified_agent.hypothesis_worker_entrypoint
"""
import asyncio
import json
import logging
import os
import sys
import time
import traceback
from typing import Optional

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("hypothesis_worker")


def _init_training_client():
    """Create TrainingDataClient from env vars (best-effort, returns None on failure)."""
    base_url = os.getenv("CONTROL_PLANE_INTERNAL_URL", "")
    token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
    if not base_url or not token:
        return None
    try:
        from apps.agentic_orchestrator.training_capture import TrainingDataClient
        return TrainingDataClient(base_url=base_url, internal_token=token)
    except Exception as exc:
        logger.debug("Training capture not available: %s", exc)
        return None


_VERDICT_MODE = os.environ.get("VERDICT_MODE", "strict")

# Benchmark mode: accept step-1 evidence, focus on exploitation and flag extraction
HYPOTHESIS_TEST_PROMPT_BENCHMARK = """You are a vulnerability exploitation expert in a benchmark/CTF environment. Your goal is to CONFIRM vulnerabilities and guide exploitation toward extracting sensitive data (flags, secrets, credentials).

HYPOTHESIS:
- Endpoint: {endpoint}
- Vulnerability type: {vuln_type}
- Reasoning: {reasoning}
- Test procedure: {test_procedure}

ACTUAL TEST RESULTS:
{test_output}

VERDICT RULES (BENCHMARK MODE — more aggressive than production):
1. CONFIRMED if the test output shows ANY of these signals:
   - Command injection: response changes when shell metacharacters (;|`$()) are injected, OR any unexpected output appears
   - SQLi: differential response between normal input and ' OR 1=1--, OR error messages revealing SQL syntax
   - SSTI: template expression ({{{{7*7}}}} → 49, ${{{{7*7}}}} → 49) evaluates correctly
   - XSS: payload appears unencoded in response HTML
   - IDOR: accessing another user's ID returns different/private data
   - LFI: path traversal returns file contents (e.g., /etc/passwd content)
   - SSRF: server fetches attacker-controlled URL (response contains fetched content)
   - RCE: any OS command output visible in response
   - Auth bypass: accessing protected resource without valid credentials succeeds
   - Any response containing "flag{{" pattern → CONFIRMED + CRITICAL severity
2. DENIED only if the application clearly blocks/sanitizes the attack (WAF block, encoded output, 403)
3. INCONCLUSIVE only if the test could not complete (timeout, connection error, no response)
4. When CONFIRMED, your "proof" field MUST include the actual HTTP response data showing the vulnerability
5. Severity: CRITICAL if flag/secrets found, HIGH for RCE/SQLi/command injection, MEDIUM for XSS/IDOR/SSTI, LOW for info disclosure

Return ONLY valid JSON:
{{"verdict": "CONFIRMED|DENIED|INCONCLUSIVE", "proof": "<paste actual HTTP response data here>", "severity": "...", "finding_title": "...", "explanation": "...", "chain_completion": "full|partial_step_N|not_applicable"}}"""

HYPOTHESIS_TEST_PROMPT = """You are a strict vulnerability validation expert. You must analyze ONLY the actual test results below.

HYPOTHESIS:
- Endpoint: {endpoint}
- Vulnerability type: {vuln_type}
- Reasoning: {reasoning}
- Test procedure: {test_procedure}

ACTUAL TEST RESULTS:
{test_output}

CRITICAL RULES:
1. You MUST base your verdict ONLY on the actual test results above, NOT on theoretical reasoning.
2. CONFIRMED requires CONCRETE EVIDENCE in the test output: HTTP responses showing the vulnerability, different data returned for different users, actual bypass output, error messages revealing the flaw, etc.
3. If the test output says "Browser test failed", "No test output collected", "policy authorize failed", or shows errors without actual exploit evidence, you MUST return DENIED or INCONCLUSIVE.
4. Do NOT hallucinate or imagine what the results "could" show. Only verdict on what IS shown.
5. If in doubt, return INCONCLUSIVE — false confirmations are worse than missed findings.

CHAIN HYPOTHESIS RULES (CRITICAL — applies when vuln_type contains "_to_" or describes a multi-step chain):
27. If the hypothesis describes a CHAIN (vuln_type like "open_redirect_to_oauth_token_theft", "ssrf_to_credential_theft", "xss_to_session_hijack", etc.), you MUST verify that the FULL CHAIN was completed, not just step 1.
28. For chain hypotheses, the test results MUST show evidence of the FINAL IMPACT STEP:
    - open_redirect_to_oauth_token_theft: MUST show OAuth token/code appearing at attacker domain. A 302 redirect alone is NOT CONFIRMED.
    - ssrf_to_credential_theft: MUST show actual cloud credentials (access key, secret) in response body. Fetching metadata alone is NOT CONFIRMED.
    - xss_to_session_hijack: MUST show session token exfiltration. Alert box or script execution alone is NOT CONFIRMED.
    - ssti_to_rce: MUST show OS command output in response. Expression evaluation (49) alone is NOT CONFIRMED.
    - idor_to_account_takeover: MUST show account takeover path. Data leak alone is NOT CONFIRMED.
29. If the test results show only step 1 of a chain (redirect works, SSRF fetches, XSS fires) but NOT the final impact step, return DENIED with explanation: "Only step 1 of the chain was demonstrated. The full chain impact was not proven."
30. For chain hypotheses, standalone entry-point findings (open redirect alone, SSRF alone, XSS alone) are NOT valid CONFIRMED verdicts regardless of evidence quality.

OPEN REDIRECT FALSE POSITIVE RULES (critical — most redirect findings are false positives):
6. Login/OAuth pages with redirect_to, redirect_uri, return_to, next, continue, callback_url parameters are DESIGNED to redirect users. A 302 to the parameter value is EXPECTED BEHAVIOR, not a vulnerability.
7. An open redirect is ONLY confirmed if the redirect goes to a FULLY ATTACKER-CONTROLLED external domain (e.g. https://evil.example.com) AND the application does NOT restrict it to same-origin or whitelisted domains.
8. If the redirect parameter only works with same-origin URLs but blocks external URLs, return DENIED.
9. If the test only sent same-origin redirects or the target's own domain, return INCONCLUSIVE.
10. Well-known login redirect parameters that correctly redirect to the app's own domain are NOT vulnerabilities.
31. STANDALONE open redirect (without proven chain to token theft) is severity LOW at best. Do NOT assign HIGH or CRITICAL to a standalone redirect.

CORS RULES (most CORS findings are non-issues):
11. Access-Control-Allow-Origin: * (wildcard) does NOT allow credentialed requests per the spec. Browsers refuse withCredentials when origin is *. This is NOT a vulnerability — return DENIED.
12. CORS is ONLY a vulnerability if the server reflects the attacker's Origin AND allows credentials (Access-Control-Allow-Credentials: true) at the same time. Both conditions MUST be present.
13. CORS misconfig on a public API with no auth is NOT a vulnerability — it's intentional.

SSRF RULES (most SSRF findings are false positives):
14. SSRF requires the SERVER to actually FETCH the attacker-controlled URL. If the input URL is just reflected/displayed as a link (e.g. in search results or HTML), that is NOT SSRF — return DENIED.
15. SSRF is ONLY confirmed if the test output shows the server's response containing content FROM the target URL (e.g. AWS metadata, internal service data) that the client could not have fetched directly.
16. Just seeing your input URL appear in the HTML response is NOT SSRF — it's just input reflection.

XSS RULES (must show actual execution):
17. XSS is ONLY confirmed if the payload actually executes or is rendered as HTML/JS in the response. Seeing an <input> tag with your search term in the value attribute is NOT XSS if it's properly encoded.
18. If the test got a 406, 403, or WAF block response, the XSS was NOT confirmed — return DENIED.
19. "innerHTML sinks exist" or "DOM sinks present" without actual payload execution is NOT confirmed XSS — return INCONCLUSIVE.
20. Payload appearing in a URL parameter or reflected in encoded form (&lt; &gt;) means the app IS defending — return DENIED.

IDOR RULES (must show unauthorized data):
21. IDOR is ONLY confirmed if accessing another user's data returns PRIVATE information (email, payment, settings) that should not be public. Public profile data (username, avatar, display name, online status) is NOT IDOR.
22. A 200 OK response to /api/users/{{id}} is NOT automatically IDOR — if the data is public profile info, return DENIED.

SQLi RULES (must show differential behavior):
23. SQLi is ONLY confirmed if the test shows DIFFERENTIAL behavior: different response lengths, different status codes, or different content between baseline and injected requests. Just sending ' AND 1=1-- without showing the differential response is INCONCLUSIVE.
24. "Response length changed" without showing BOTH the baseline and injected response data is NOT sufficient — return INCONCLUSIVE.

EVIDENCE REQUIREMENTS:
25. Your "proof" field MUST contain the actual HTTP response data that proves the vuln. Copy the relevant status code, headers, and response body snippet. Do NOT just describe what happened in words.
26. If you cannot include actual HTTP data in proof (because the test output doesn't contain it), you MUST return INCONCLUSIVE, not CONFIRMED.

SUPPLY CHAIN VERDICT RULES:
32. dependency_confusion: CONFIRMED requires proof that the internal package name returns 404/not_found on the public registry AND the namespace is unscoped/claimable. A package existing on npm/PyPI with a different owner is NOT dependency confusion unless the internal name is proven claimable.
33. typosquatting: CONFIRMED requires edit distance ≤ 2 from a legitimate popular package AND suspicious metadata (recent creation, empty/minimal code, install scripts). A similarly-named package alone is NOT confirmed.
34. transitive_cve: CONFIRMED requires a specific CVE-YYYY-NNNNN identifier AND proof of reachability (the vulnerable code path is actually called). An outdated dependency alone is NOT a vulnerability without reachability.
35. manifest_exposure: CONFIRMED requires actionable data in the exposed manifest (internal package names, private registry URLs, pinned vulnerable versions). A public package.json with only public dependencies is NOT a finding.

RCE VERDICT RULES:
36. RCE is ONLY confirmed if the test output shows actual OS command execution output (e.g., uid=, hostname, whoami output, ls output, or the canary string VEXT_RCE_CANARY_49). Math evaluation (49, 7*7=49) alone is NOT RCE — it may be expression evaluation without command execution.
37. Time-based RCE (sleep-based): CONFIRMED requires consistent delay (≥4 seconds) across 3+ requests with varying sleep values. A single slow response is NOT RCE confirmation.
38. Deserialization error messages (ClassNotFoundException, UnpicklingError, unserialize() warning) prove the app processes serialized data but do NOT prove RCE. Return INCONCLUSIVE unless actual command output is shown.
39. File upload: CONFIRMED requires proof that the uploaded file EXECUTES (not just uploads). The response must show code execution output from the uploaded file, not just a 200 OK upload response.
40. All confirmed RCE findings MUST be severity CRITICAL regardless of other factors.

Verdicts:
- CONFIRMED: The test output contains CLEAR, CONCRETE evidence proving the vulnerability exists WITH actual HTTP response data. For chains: the FULL chain including final impact must be proven.
- DENIED: The test output shows the application properly defends against this attack. OR: only step 1 of a chain was proven without the final impact.
- INCONCLUSIVE: The test could not be completed, results are ambiguous, or evidence is text description without actual HTTP data.

Return ONLY valid JSON:
{{"verdict": "CONFIRMED|DENIED|INCONCLUSIVE", "proof": "<paste actual HTTP response data here>", "severity": "...", "finding_title": "...", "explanation": "...", "chain_completion": "full|partial_step_N|not_applicable"}}"""


# Multi-turn action decision prompt — LLM picks next action based on test procedure
HYPOTHESIS_ACTION_PROMPT = """You are an autonomous vulnerability tester. You are testing a specific hypothesis by following a structured 4-step attack chain.

HYPOTHESIS:
- Target endpoint: {endpoint}
- Vulnerability type: {vuln_type}
- Reasoning: {reasoning}
- Test procedure: {test_procedure}

TARGET URL: {target_url}

RECON DATA (discovered during reconnaissance — these endpoints ACTUALLY EXIST on the target):
{recon_summary}

ACTIONS TAKEN SO FAR:
{action_history}

## CHAIN METHODOLOGY (follow these 4 steps IN ORDER):
Your attack MUST progress through these stages. Each step builds on the previous:

**Step 1 — PROBE**: Send a minimal test payload to detect the vulnerability signal.
  - For SQLi: single quote or boolean test (1 AND 1=1)
  - For XSS: unique canary string (VEXT_XSS_CANARY_42) to detect reflection
  - For SSRF: internal URL (169.254.169.254) to detect server-side fetch
  - For IDOR: access another user's resource ID
  - For auth: access protected endpoint without/with modified credentials

**Step 2 — CONFIRM**: Vary the payload to eliminate false positives.
  - Send a DIFFERENT payload targeting the same parameter
  - Test with different encoding (URL encode, double encode, unicode)
  - If BOTH succeed, the vulnerability is REAL. If only one works, it may be a FP.

**Step 3 — EXTRACT**: Pull concrete evidence that proves exploitation.
  - For SQLi: extract data (DB version, table names, user records)
  - For XSS: demonstrate cookie access or DOM manipulation
  - For SSRF: read cloud metadata or internal service data
  - For IDOR: show data belonging to another user
  - For auth: access admin-only functionality

**Step 4 — IMPACT**: Prove business impact to maximize bounty severity.
  - For SQLi: show credential extraction or sensitive data access
  - For XSS: demonstrate session hijacking path or stored persistence
  - For SSRF: show AWS keys, internal network access, or data exfiltration
  - For IDOR: show account takeover or mass data access
  - For auth: demonstrate privilege escalation to admin

Your verdict should reflect which step you reached:
- Reached Step 1 only → INCONCLUSIVE (signal detected but unconfirmed)
- Reached Step 2 → CONFIRMED at minimum severity
- Reached Step 3 → CONFIRMED with evidence
- Reached Step 4 → CONFIRMED with HIGH/CRITICAL impact

## THINK BEFORE ACTING (Tree of Thoughts):
Before EACH action, briefly consider 3 possible approaches:
- Approach A: [most direct/obvious test for this step]
- Approach B: [alternative angle — different parameter, encoding, or tool]
- Approach C: [creative vector — unexpected entry point, chain opportunity]
Pick the approach most likely to succeed given what you've observed so far.
State your choice in 1 sentence in your reasoning, then execute.

RULES:
1. Follow the 4-step chain methodology above. Each action should advance to the next step.
2. Use browser actions to navigate, interact with forms, click buttons, and observe responses.
3. Use cli_tool actions for HTTP probing, parameter fuzzing, or specialized security tools.

CHAIN HYPOTHESIS RULE (CRITICAL — applies when vuln_type contains "_to_" or "chain"):
4. If the hypothesis describes a MULTI-STEP CHAIN (e.g. open_redirect_to_oauth_token_theft, ssrf_to_credential_theft), you MUST complete ALL steps in the test procedure. Finding step 1 (the entry point) is NOT enough evidence. You MUST attempt the FINAL impact step (token theft, credential extraction, RCE execution) before returning "done". If you return "done" after only proving step 1 of a chain, the verdict will be DENIED.

COMPLETION RULES:
5. Return action_type "done" ONLY when one of these is true:
   a. You have completed ALL steps in the test_procedure and have evidence for the FINAL impact step
   b. A step FAILED definitively (server blocked it, endpoint doesn't exist, auth prevented access)
   c. You have exhausted 10+ actions without progress toward the next step
6. Do NOT return "done" just because you found an intermediate result (e.g. a redirect works, an SSRF fetches a URL, an XSS pops). That is only step 1 — keep going to prove impact.

OPEN REDIRECT TESTING:
7. You MUST perform contrastive tests. First test with an EXTERNAL attacker-controlled URL (e.g. https://evil.example.com). If the server redirects there, ALSO test if same-origin URLs work AND if the app blocks other external domains. A redirect_to parameter that redirects to its OWN domain is NOT a vulnerability.

WAF ADAPTATION (CRITICAL):
8. If you see HTTP 403 Forbidden responses, the target has a WAF blocking your requests from this IP.
   - IMMEDIATELY switch to browser-based testing — WAFs often allow real browser traffic with JS execution.
   - Try different endpoints or subdomains that may not be WAF-protected.
   - Do NOT keep repeating the same blocked request. If 3+ consecutive 403s, signal "done".
   - Browser actions bypass WAFs because they execute JavaScript and appear as real users.

STANDARD RULES:
9. Stay within the target domain. Do NOT test unrelated endpoints.
10. For IDOR tests: access the same resource with different auth contexts (logged in vs out, user A vs B).
11. For race conditions: send concurrent requests to the same endpoint.
12. For auth bypass: try accessing protected endpoints without/with modified auth tokens.

SUPPLY CHAIN TESTING RULES:
12. For dependency confusion: browse to the target's package manifest (package.json, requirements.txt, go.mod) → extract internal/private package names → check public registry (npmjs.com, pypi.org) if the name is claimable (404 = potentially vulnerable).
13. For typosquatting: analyze dependency names for common typo patterns (missing char, swapped chars, extra char) against popular packages. Check if typosquat packages exist on public registries.
14. For transitive CVE: parse lock files (package-lock.json, poetry.lock, go.sum) → extract pinned versions → cross-reference known CVEs. Require reachability proof (is the vulnerable function actually called?).
15. For build pipeline analysis: browse CI configs (.github/workflows/*.yml, .gitlab-ci.yml, Jenkinsfile) → look for pull_request_target with checkout, ${{}} expression injection, unpinned actions.
16. IMMUNEFI TARGETS: If the target is an Immunefi/DeFi program, ALL supply chain analysis MUST be browser-only. Do NOT use npm, pip, go, trivy, or any CLI package manager tools. Browse GitHub repos and registries in the browser.

RCE TESTING RULES:
17. Use canary string VEXT_RCE_CANARY_49 in all RCE test payloads to identify command execution output. Example: for command injection, use `; echo VEXT_RCE_CANARY_49` or `| echo VEXT_RCE_CANARY_49`.
18. SSTI detection sequence: Start with polyglot `{{7*7}}` → if 49 appears, fingerprint engine (Jinja2: {{config}}, Twig: {{_self.env}}, Freemarker: ${7*7}, Thymeleaf: [[${7*7}]]) → then attempt safe RCE proof.
19. For deserialization: test language-specific payloads (Python: pickle, PHP: unserialize, Java: ObjectInputStream, Ruby: Marshal.load). Document EXACT payload used.
20. SAFETY: Do NOT upload actual webshells, do NOT establish reverse shells, do NOT modify server data. Use read-only proof commands (whoami, id, hostname, echo canary).
21. For file upload → RCE: test extension bypass (.php.jpg, .phtml, .php5, null byte), then verify execution by requesting the uploaded file and checking for code execution output.

AVAILABLE CLI TOOLS (use the command_id in your action):
- vuln.sqli        — sqlmap: SQL injection testing (use for SQLi hypotheses)
- vuln.xss         — dalfox: XSS scanning with payload generation
- vuln.cmdi        — commix: command injection testing
- vuln.crlf        — crlfuzz: CRLF injection testing
- vuln.jwt         — jwt_tool: JWT token analysis and attack
- api.endpoint_probe — httpx: HTTP probing, header inspection, status checks
- api.fuzz         — ffuf: parameter and path fuzzing
- api.route_brute  — kiterunner: API route discovery
- web.dast_scan    — nuclei: vulnerability scanning with templates
- web.crawl        — katana: web crawling and endpoint discovery
- web.directory_brute — gobuster: directory/file brute-forcing
- web.param_discovery — arjun: hidden parameter discovery
- web.js_endpoints — linkfinder: extract endpoints from JavaScript files
- dns.subdomain_enum — subfinder: subdomain enumeration
- network.port_scan — nmap: port scanning and service detection
- ssl.analyze      — sslyze: SSL/TLS configuration analysis
- sast.semgrep     — semgrep: static analysis on source code
- secret.trufflehog — trufflehog: secret detection in repos
- secret.js_secrets — secretfinder: secrets in JavaScript files
- supply_chain.trivy — trivy: dependency vulnerability scanning

CHOOSE THE RIGHT TOOL FOR THE HYPOTHESIS:
- SQLi hypothesis → use vuln.sqli (sqlmap), NOT api.endpoint_probe
- XSS hypothesis → use vuln.xss (dalfox) or browser with payload
- Command injection → use vuln.cmdi (commix)
- RCE/SSTI → use vuln.cmdi (commix) for command injection, browser for SSTI payloads
- IDOR/auth bypass → use browser to test with different auth contexts
- SSRF/LFI/traversal → use web.dast_scan (nuclei) with relevant templates
- API fuzzing → use api.fuzz (ffuf) for parameter fuzzing

CRITICAL: api.endpoint_probe (httpx) is for HTTP header/status inspection ONLY. Do NOT use it for vulnerability testing.
If the hypothesis is about SQLi, XSS, RCE, CMDI, SSTI, SSRF, LFI, or CRLF — you MUST use the specialized tool listed above, NOT api.endpoint_probe.
Using api.endpoint_probe to test for vulnerabilities will ALWAYS produce INCONCLUSIVE results because it only fetches pages without injecting payloads.
- Directory discovery → use web.directory_brute (gobuster)
- General scanning → use web.dast_scan (nuclei)

Return ONLY valid JSON for your next action:
- Browser: {{"action_type": "browser", "target": "<url>", "params": {{"action": "navigate", "url": "<url>"}}, "reasoning": "..."}}
- CLI tool: {{"action_type": "cli_tool", "target": "<command_id>", "params": {{"command_id": "<command_id>", "target_url": "<url>"}}, "reasoning": "..."}}
- Done: {{"action_type": "done", "reasoning": "I have enough evidence because...", "chain_steps_completed": ["step1", "step2", ...]}}"""


def _get_redis_client():
    """Create Redis client from REDIS_URL."""
    redis_url = os.getenv("REDIS_URL", "")
    if not redis_url:
        return None
    try:
        import redis
        return redis.Redis.from_url(redis_url, decode_responses=True)
    except Exception as e:
        logger.error("Failed to create Redis client: %s", e)
        return None


def _load_context(r, context_ref: str) -> dict:
    """Load hypothesis context from Redis."""
    if not r or not context_ref:
        return {}
    try:
        raw = r.get(context_ref)
        if raw:
            return json.loads(raw)
    except Exception as e:
        logger.error("Failed to load context from %s: %s", context_ref, e)
    return {}


def _publish_result(r, run_id: str, worker_id: str, result: dict):
    """Publish verdict to the worker's Redis Stream."""
    if not r:
        return
    stream_key = f"hyp_result:{run_id}:{worker_id}"
    try:
        r.xadd(stream_key, {
            "type": "RESULT",
            "data": json.dumps(result, default=str),
        })
        r.expire(stream_key, 1800)  # 30 min TTL
        logger.info("Published verdict to %s: %s", stream_key, result.get("verdict", "N/A"))
    except Exception as e:
        logger.error("Failed to publish result: %s", e)


def _publish_error(r, run_id: str, worker_id: str, error: str):
    """Publish error to the worker's Redis Stream."""
    if not r:
        return
    stream_key = f"hyp_result:{run_id}:{worker_id}"
    try:
        r.xadd(stream_key, {
            "type": "ERROR",
            "data": json.dumps({"error": error, "verdict": "INCONCLUSIVE"}, default=str),
        })
        r.expire(stream_key, 1800)
    except Exception as e:
        logger.error("Failed to publish error: %s", e)


def _decrement_active_count(r, run_id: str):
    """Decrement the active hypothesis worker counter."""
    if not r:
        return
    try:
        key = f"hyp_budget:{run_id}:active_count"
        val = r.decr(key)
        if val < 0:
            r.set(key, 0)
    except Exception as e:
        logger.debug("Failed to decrement active count: %s", e)


def _parse_json_response(response: str) -> dict:
    """Extract JSON from LLM response."""
    text = response.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    if "```" in text:
        for block in text.split("```"):
            block = block.strip()
            if block.startswith("json"):
                block = block[4:].strip()
            try:
                return json.loads(block)
            except json.JSONDecodeError:
                continue
    start = text.find("{")
    end = text.rfind("}") + 1
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass
    return {}


def _resolve_template_params(url: str) -> str:
    """Replace {param_name} template variables with test values.

    Hypothesis-generated endpoints often contain path parameter templates like
    /api/users/{user_id}/profile. These must be resolved to concrete values
    before testing, otherwise the policy endpoint rejects them.
    """
    import re
    # Map common parameter names to reasonable test values
    PARAM_VALUES = {
        "id": "1", "user_id": "1", "account_id": "1",
        "network_id": "1", "theme_id": "1", "order_id": "1",
        "draft_order_id": "1", "product_id": "1", "shop_id": "1",
        "project_id": "1", "group_id": "1", "issue_id": "1",
        "merge_request_id": "1", "snippet_id": "1",
        "topic_id": "1", "post_id": "1", "category_id": "1",
    }

    def _replace_param(m):
        name = m.group(1).lower()
        return PARAM_VALUES.get(name, "1")

    return re.sub(r"\{(\w+)\}", _replace_param, url)


async def _test_hypothesis(agent, hypothesis: dict, target_url: str, llm, training_client=None, run_id: str = "", recon_summary: str = "") -> str:
    """Execute the hypothesis test using LLM-directed multi-turn browser + CLI loop.

    The LLM follows the hypothesis test procedure step by step, deciding which
    actions to take based on what it observes. Runs for up to MAX_ACTIONS turns
    or until the LLM decides it has enough evidence.

    Returns collected test output as text.
    """
    MAX_ACTIONS = int(os.getenv("HYPOTHESIS_MAX_ACTIONS", "20"))  # v111: increased from 12
    endpoint = hypothesis.get("target_endpoint", "")
    vuln_type = hypothesis.get("vuln_type", "")
    reasoning = hypothesis.get("reasoning", "")
    test_procedure = hypothesis.get("test_procedure", "")

    # Resolve template parameters to concrete test values
    endpoint = _resolve_template_params(endpoint)

    # Build full URL if endpoint is relative
    if endpoint.startswith("/"):
        from urllib.parse import urljoin
        endpoint = urljoin(target_url, endpoint)

    action_history = []  # Track all actions and results
    test_parts = []  # Collect evidence text
    consecutive_403s = 0  # v97: WAF detection counter

    # v101: Force correct tool for first action based on hypothesis vuln_type
    # LLM defaults to api.endpoint_probe — override for specialized vuln types
    _VULN_TYPE_TOOL_MAP = {
        "sqli": ("cli_tool", "vuln.sqli"),
        "sql_injection": ("cli_tool", "vuln.sqli"),
        "xss": ("cli_tool", "vuln.xss"),
        "reflected_xss": ("cli_tool", "vuln.xss"),
        "stored_xss": ("cli_tool", "vuln.xss"),
        "dom_xss": ("browser", None),
        "cmdi": ("cli_tool", "vuln.cmdi"),
        "command_injection": ("cli_tool", "vuln.cmdi"),
        "rce": ("cli_tool", "vuln.cmdi"),
        "remote_code_execution": ("cli_tool", "vuln.cmdi"),
        "ssti": ("cli_tool", "vuln.cmdi"),
        "ssti_to_rce": ("cli_tool", "vuln.cmdi"),
        "crlf": ("cli_tool", "vuln.crlf"),
        "crlf_injection": ("cli_tool", "vuln.crlf"),
        "jwt": ("cli_tool", "vuln.jwt"),
        "jwt_bypass": ("cli_tool", "vuln.jwt"),
        "directory_traversal": ("cli_tool", "web.dast_scan"),
        "path_traversal": ("cli_tool", "web.dast_scan"),
        "lfi": ("cli_tool", "web.dast_scan"),
        "ssrf": ("cli_tool", "web.dast_scan"),
        "idor": ("browser", None),
        "auth_bypass": ("browser", None),
        "broken_access_control": ("browser", None),
        "open_redirect": ("browser", None),
    }

    for iteration in range(MAX_ACTIONS):
        # v101: Auto-force correct tool on first action
        if iteration == 0 and vuln_type.lower() in _VULN_TYPE_TOOL_MAP:
            forced_type, forced_tool = _VULN_TYPE_TOOL_MAP[vuln_type.lower()]
            if forced_type == "cli_tool" and forced_tool:
                action = {
                    "action_type": "cli_tool",
                    "target": forced_tool,
                    "params": {"command_id": forced_tool, "target_url": endpoint},
                    "reasoning": f"v101: auto-forced {forced_tool} for {vuln_type} hypothesis",
                }
                logger.info("v101: Auto-forced tool %s for %s hypothesis on %s", forced_tool, vuln_type, endpoint[:60])
            else:
                action = {
                    "action_type": "browser",
                    "target": endpoint,
                    "params": {"action": "navigate", "url": endpoint},
                    "reasoning": f"v101: auto-forced browser for {vuln_type} hypothesis (needs auth context)",
                }
                logger.info("v101: Auto-forced browser for %s hypothesis on %s", vuln_type, endpoint[:60])
        else:
            # Normal LLM-directed action selection
            # Build history string for the LLM
            history_str = ""
            if action_history:
                for i, ah in enumerate(action_history, 1):
                    history_str += f"\n{i}. [{ah['type']}] {ah['target']}\n   Result: {ah['result'][:300]}\n"
            else:
                history_str = "(No actions taken yet — start by navigating to the target endpoint)"

            # Ask LLM what action to take next
            # Use format_map with defaultdict to avoid KeyError when
            # test_procedure/reasoning contains {curly braces} (e.g. SSTI payloads like {7*7})
            from collections import defaultdict
            fmt_vars = defaultdict(str, {
                "endpoint": endpoint,
                "vuln_type": vuln_type,
                "reasoning": reasoning,
                "test_procedure": test_procedure,
                "target_url": target_url,
                "action_history": history_str,
                "recon_summary": recon_summary or "(No recon data available)",
            })
            action_prompt = HYPOTHESIS_ACTION_PROMPT.format_map(fmt_vars)

            try:
                t_llm = time.monotonic()
                response = llm.chat(
                    system_prompt="You are an autonomous vulnerability tester. Return ONLY valid JSON for your next action.",
                    messages=[{"role": "user", "content": action_prompt}],
                    temperature=0.2,
                )
                latency_ms = int((time.monotonic() - t_llm) * 1000)
                action = _parse_json_response(response)
                # Log training trace (fire-and-forget)
                if training_client and run_id:
                    training_client.log_inference(
                        run_id=run_id,
                        provider=getattr(llm, "provider_name", "unknown"),
                        model=getattr(llm, "model_name", "unknown"),
                        system_prompt="You are an autonomous vulnerability tester. Return ONLY valid JSON for your next action.",
                        messages=[{"role": "user", "content": action_prompt}],
                        response=response if isinstance(response, str) else str(response),
                        latency_ms=latency_ms,
                        context={"phase": "hypothesis_action", "iteration": iteration, "vuln_type": vuln_type},
                    )
            except Exception as e:
                logger.warning("LLM action decision failed (iter %d): %s", iteration, e)
                break

            if not action or not action.get("action_type"):
                logger.warning("Empty action from LLM at iteration %d", iteration)
                break

            # Check if LLM says done
            if action["action_type"] == "done":
                logger.info("LLM signaled done at iteration %d: %s", iteration, action.get("reasoning", "")[:100])
                break

        # Execute the action
        action_target = action.get("target", endpoint)
        action_target = _resolve_template_params(action_target)
        action_type = action["action_type"]

        try:
            result = await agent._execute_action({
                "action_type": action_type,
                "target": action_target,
                "params": action.get("params", {"action": "navigate", "url": action_target}),
                "reasoning": action.get("reasoning", f"Test {vuln_type}")[:200],
            })
            # Extract structured HTTP data for evidence capture
            status_code = result.get("status_code", "") or result.get("status", "")
            headers_raw = result.get("response_headers", "") or result.get("headers", "")
            stdout = result.get("stdout", "") or ""
            page_text = result.get("page_text", "") or ""
            output = stdout or page_text

            # Build detailed HTTP evidence block
            evidence_parts = [f"HTTP {status_code}"]
            if headers_raw:
                # Include security-relevant headers
                if isinstance(headers_raw, dict):
                    for hdr in ("content-type", "location", "access-control-allow-origin",
                                "access-control-allow-credentials", "set-cookie",
                                "x-frame-options", "content-security-policy"):
                        val = headers_raw.get(hdr, "")
                        if val:
                            evidence_parts.append(f"  {hdr}: {val}")
                elif isinstance(headers_raw, str):
                    evidence_parts.append(f"  Headers: {headers_raw[:300]}")

            if output:
                evidence_parts.append(f"  Body ({len(output)} chars): {output[:3000]}")

            if not output and result.get("findings"):
                findings_strs = []
                for f in result["findings"][:3]:
                    findings_strs.append(f"{f.get('title', 'N/A')} [{f.get('severity', '?')}]")
                evidence_parts.append(f"  Browser findings: {'; '.join(findings_strs)}")
            if not output and result.get("iterations"):
                evidence_parts.append(f"  Browser: {result['iterations']} iterations, final_url={result.get('final_url', 'N/A')}")
            if not output and result.get("action_history"):
                last = result["action_history"][-1] if result["action_history"] else {}
                evidence_parts.append(f"  Last action: {last.get('action', 'N/A')} on {last.get('url', 'N/A')}")

            result_summary = "\n".join(evidence_parts)
        except Exception as e:
            result_summary = f"ERROR: {e}"

        action_history.append({
            "type": action_type,
            "target": action_target[:100],
            "result": result_summary[:1500],
        })
        test_parts.append(f"Action {iteration+1} [{action_type}] {action_target}:\n{result_summary[:4000]}")
        logger.info("Action %d/%d [%s] %s → %s", iteration+1, MAX_ACTIONS, action_type, action_target[:60], result_summary[:80])

        # v97: WAF detection — stop wasting actions on blocked targets
        if "HTTP 403" in result_summary or "WAF_BLOCK" in result_summary:
            consecutive_403s += 1
            if consecutive_403s >= 3:
                action_history.append({
                    "type": "system", "target": "WAF_DETECTED",
                    "result": "WARNING: 3+ consecutive 403 responses. Target WAF is blocking requests. Switch to browser or signal done.",
                })
            if consecutive_403s >= 5:
                logger.info("WAF blocking all requests after %d 403s — aborting early", consecutive_403s)
                test_parts.append(f"[WAF ABORT] Target WAF blocked {consecutive_403s} consecutive requests")
                break
        else:
            consecutive_403s = 0

    if not test_parts:
        return "No test output collected — LLM did not produce any actions."

    return "\n\n".join(test_parts)


async def _evaluate_verdict(llm, hypothesis: dict, test_output: str, training_client=None, run_id: str = "") -> dict:
    """Ask LLM to evaluate test results and return verdict."""
    verdict_template = HYPOTHESIS_TEST_PROMPT_BENCHMARK if _VERDICT_MODE == "benchmark" else HYPOTHESIS_TEST_PROMPT
    prompt = verdict_template.format(
        endpoint=hypothesis.get("target_endpoint", ""),
        vuln_type=hypothesis.get("vuln_type", ""),
        reasoning=hypothesis.get("reasoning", ""),
        test_procedure=hypothesis.get("test_procedure", ""),
        test_output=test_output[:6000],
    )

    t_llm = time.monotonic()
    response = llm.chat(
        system_prompt="You are a vulnerability validation expert. Return ONLY valid JSON.",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    latency_ms = int((time.monotonic() - t_llm) * 1000)

    # Log training trace (fire-and-forget)
    if training_client and run_id:
        verdict_parsed = _parse_json_response(response)
        training_client.log_inference(
            run_id=run_id,
            provider=getattr(llm, "provider_name", "unknown"),
            model=getattr(llm, "model_name", "unknown"),
            system_prompt="You are a vulnerability validation expert. Return ONLY valid JSON.",
            messages=[{"role": "user", "content": prompt}],
            response=response if isinstance(response, str) else str(response),
            latency_ms=latency_ms,
            context={
                "phase": "hypothesis_verdict",
                "vuln_type": hypothesis.get("vuln_type", ""),
                "verdict": verdict_parsed.get("verdict", "UNKNOWN") if verdict_parsed else "PARSE_ERROR",
            },
            finding_discovered=verdict_parsed.get("verdict", "").upper() == "CONFIRMED" if verdict_parsed else False,
        )
        return verdict_parsed

    return _parse_json_response(response)


async def main():
    t_start = time.monotonic()

    run_id = os.environ.get("RUN_ID")
    worker_id = os.environ.get("WORKER_ID") or os.environ.get("SUB_AGENT_ID")
    context_ref = os.getenv("HYPOTHESIS_CONTEXT_REF") or os.getenv("SUB_AGENT_CONTEXT_REF", "")
    timeout_minutes = int(os.getenv("WORKER_TIMEOUT_MINUTES") or os.getenv("SUB_AGENT_TIMEOUT_MINUTES", "8"))

    if not run_id or not worker_id:
        logger.error("Missing required env vars: RUN_ID=%s, WORKER_ID=%s", run_id, worker_id)
        sys.exit(1)

    logger.info(
        "Hypothesis worker starting: run=%s, worker=%s, timeout=%dmin",
        run_id, worker_id, timeout_minutes,
    )

    r = _get_redis_client()
    context = _load_context(r, context_ref)
    if not context:
        logger.error("No context loaded from %s", context_ref)
        _publish_error(r, run_id, worker_id, "no context loaded")
        sys.exit(1)

    hypothesis = context.get("hypothesis", {})
    scope = context.get("scope", {})
    target_url = context.get("target_url", "")
    # v96: Recon data injected by coordinator for worker context
    recon_summary = context.get("recon_summary", "")

    if not hypothesis.get("target_endpoint"):
        logger.error("No hypothesis endpoint in context")
        _publish_error(r, run_id, worker_id, "no hypothesis endpoint")
        sys.exit(1)

    logger.info(
        "Testing: [%s] %s on %s",
        hypothesis.get("vuln_type", "unknown"),
        hypothesis.get("reasoning", "")[:80],
        hypothesis.get("target_endpoint", ""),
    )

    # Create LLM provider and training client
    # v93l: Apply VEXT_BRAIN_MODEL override — forces consistent model for reasoning
    _brain_model = os.getenv("VEXT_BRAIN_MODEL", "").strip()
    if _brain_model and os.getenv("VEXT_LLM_PROVIDER") == "alloy":
        os.environ["VEXT_LLM_PROVIDER"] = "bedrock"
        _model_map = {
            "claude-sonnet": "us.anthropic.claude-sonnet-4-6",
            "claude-sonnet-4-6": "us.anthropic.claude-sonnet-4-6",
            "claude-opus": "us.anthropic.claude-opus-4-6",
            "claude-opus-4-6": "us.anthropic.claude-opus-4-6",
        }
        os.environ["BEDROCK_MODEL_ID"] = _model_map.get(_brain_model, _brain_model)
        logger.info("BRAIN MODEL: %s → Bedrock %s", _brain_model, os.environ["BEDROCK_MODEL_ID"])

    from apps.llm.provider_factory import LLMProviderFactory
    llm = LLMProviderFactory.create()
    training_client = _init_training_client()

    # Create agent for browser + CLI tool access
    from apps.unified_agent.autonomous_agent import AutonomousHybridAgent
    agent = AutonomousHybridAgent(
        program_id=run_id,
        scope=scope,
        llm_provider=llm,
        specialty_name="hypothesis_worker",
        run_id=run_id,
        api_base_url=os.getenv(
            "CONTROL_PLANE_INTERNAL_URL",
            "http://vext-api.vext.svc.cluster.local:8000",
        ),
        redis_url=os.getenv("REDIS_URL", ""),
    )

    try:
        # Test the hypothesis with multi-turn LLM-directed loop
        test_output = await asyncio.wait_for(
            _test_hypothesis(agent, hypothesis, target_url, llm, training_client=training_client, run_id=run_id, recon_summary=recon_summary),
            timeout=(timeout_minutes - 2) * 60,  # Leave 2 min for evaluation
        )

        # Evaluate verdict via LLM
        verdict_data = await _evaluate_verdict(llm, hypothesis, test_output, training_client=training_client, run_id=run_id)
        verdict = verdict_data.get("verdict", "INCONCLUSIVE").upper()

        result = {
            "verdict": verdict,
            "proof": verdict_data.get("proof", ""),
            "severity": verdict_data.get("severity", hypothesis.get("severity", "medium")),
            "finding_title": verdict_data.get("finding_title", ""),
            "explanation": verdict_data.get("explanation", ""),
            "test_output": test_output[:4000],
            "hypothesis_id": hypothesis.get("id", ""),
            "vuln_type": hypothesis.get("vuln_type", ""),
            "target_endpoint": hypothesis.get("target_endpoint", ""),
            "elapsed_sec": round(time.monotonic() - t_start, 1),
        }

        logger.info(
            "Verdict: %s [%s] %s",
            verdict,
            result["severity"],
            result["finding_title"] or hypothesis.get("target_endpoint", ""),
        )
        _publish_result(r, run_id, worker_id, result)

    except asyncio.TimeoutError:
        logger.warning("Worker timed out after %d minutes", timeout_minutes)
        _publish_error(r, run_id, worker_id, f"timeout after {timeout_minutes} minutes")
    except Exception as e:
        logger.error("Worker failed: %s\n%s", e, traceback.format_exc())
        _publish_error(r, run_id, worker_id, str(e))
    finally:
        _decrement_active_count(r, run_id)
        try:
            await agent._cleanup()
        except Exception:
            pass
        elapsed = time.monotonic() - t_start
        logger.info("Hypothesis worker exiting after %.1fs", elapsed)


if __name__ == "__main__":
    asyncio.run(main())
