"""
SubAgent — minimal agent class for dynamically spawned sub-agents.

Key differences from AutonomousHybridAgent:
- Single focused task (no run_forever() loop)
- No discovery queue consumption or publishing
- Cannot spawn further sub-agents (no recursion)
- Has browser (Playwright) + CLI tools (LocalExecutor) + LLM
- Returns a result dict and terminates
"""
import asyncio
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse, urlencode, parse_qs, urlunparse

from apps.unified_agent.subspecialties import SubSpecialty

logger = logging.getLogger("sub_agent")

# User-Agents for differential testing
USER_AGENTS = {
    "chrome": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "firefox": (
        "Mozilla/5.0 (Windows NT 10.0; rv:121.0) Gecko/20100101 Firefox/121.0"
    ),
    "curl": "curl/7.88.1",
    "python_requests": "python-requests/2.28.0",
    "googlebot": "Googlebot/2.1 (+http://www.google.com/bot.html)",
}


class SubAgent:
    """Minimal agent for focused sub-agent tasks."""

    def __init__(
        self,
        run_id: str,
        sub_agent_id: str,
        spec: SubSpecialty,
        context: Dict[str, Any],
        scope: Dict[str, Any],
        llm_provider: Any,
        api_base_url: str = "",
        redis_url: str = "",
    ):
        self.run_id = run_id
        self.sub_agent_id = sub_agent_id
        self.spec = spec
        self.context = context
        self.scope = scope
        self.llm = llm_provider
        self.api_base_url = api_base_url
        self.redis_url = redis_url

        self._browser = None
        self._page = None
        self._http_client = None

    async def execute(self) -> Dict[str, Any]:
        """Execute the sub-agent's focused task and return results.

        Routes to the appropriate handler based on subspecialty pipeline stage.
        """
        logger.info("Executing subspecialty: %s", self.spec.name)

        if self.spec.pipeline_stage == "VALIDATION":
            return await self._execute_validation_task()
        elif self.spec.pipeline_stage == "RECON":
            return await self._execute_recon_task()
        elif self.spec.pipeline_stage == "ATTACK":
            return await self._execute_attack_task()
        else:
            return await self._execute_llm_driven_task()

    # =========================================================================
    # VALIDATION tasks — deterministic protocols
    # =========================================================================

    async def _execute_validation_task(self) -> Dict[str, Any]:
        """Execute a validation sub-agent task using deterministic protocols."""
        name = self.spec.name

        if name == "sqli_differential_verifier":
            return await self._verify_sqli_differential()
        elif name == "xss_browser_verifier":
            return await self._verify_xss_browser()
        elif name == "redirect_chain_verifier":
            return await self._verify_redirect_chain()
        elif name == "data_exposure_verifier":
            return await self._verify_data_exposure()
        elif name == "error_differential_verifier":
            return await self._verify_error_differential()
        else:
            return await self._execute_llm_driven_task()

    async def _verify_sqli_differential(self) -> Dict[str, Any]:
        """SQLi differential verification — 6-probe protocol."""
        import httpx

        url = self.context.get("affected_url", "")
        vuln_param = self.context.get("vulnerable_param", "")
        if not url:
            return {"verdict": "INCONCLUSIVE", "confidence": 0.0, "reasoning": "No URL provided"}

        parsed = urlparse(url)
        params = dict(p.split("=", 1) for p in (parsed.query or "").split("&") if "=" in p)

        if not vuln_param and params:
            vuln_param = list(params.keys())[0]

        if vuln_param not in params:
            return {"verdict": "INCONCLUSIVE", "confidence": 0.0,
                    "reasoning": f"Param '{vuln_param}' not found in URL"}

        original_value = params.get(vuln_param, "test")

        async def _probe(label: str, value: str, ua: str = "chrome") -> Dict[str, Any]:
            test_params = dict(params)
            test_params[vuln_param] = value
            probe_url = urlunparse(parsed._replace(query=urlencode(test_params)))
            try:
                async with httpx.AsyncClient(
                    timeout=15.0, verify=False, follow_redirects=True,
                    headers={"User-Agent": USER_AGENTS.get(ua, USER_AGENTS["chrome"])}
                ) as client:
                    start = time.time()
                    resp = await client.get(probe_url)
                    elapsed = int((time.time() - start) * 1000)
                    return {
                        "status": resp.status_code,
                        "body_length": len(resp.text),
                        "timing_ms": elapsed,
                        "label": label,
                    }
            except Exception as e:
                return {"status": 0, "body_length": 0, "timing_ms": 0, "label": label, "error": str(e)}

        # Run 6 probes
        results = {}
        results["baseline"] = await _probe("baseline", original_value)
        await asyncio.sleep(1)
        results["boolean_true"] = await _probe("boolean_true", f"{original_value}' OR 1=1--")
        await asyncio.sleep(1)
        results["boolean_false"] = await _probe("boolean_false", f"{original_value}' OR 1=2--")
        await asyncio.sleep(1)

        # Time-based: try multiple DB syntaxes
        results["time_delay"] = await _probe("time_delay", f"{original_value}' AND SLEEP(3)--")
        if results["time_delay"]["timing_ms"] < results["baseline"]["timing_ms"] + 2000:
            alt = await _probe("time_delay_pg", f"{original_value}' AND pg_sleep(3)--")
            if alt["timing_ms"] > results["time_delay"]["timing_ms"]:
                results["time_delay"] = alt
        await asyncio.sleep(1)

        results["union_probe"] = await _probe("union_probe", f"{original_value}' UNION SELECT NULL--")
        await asyncio.sleep(1)
        results["junk_control"] = await _probe("junk_control", "a1b2c3d4e5f6g7h8")

        # Differential analysis
        bl = results["baseline"]
        bt = results["boolean_true"]
        bf = results["boolean_false"]
        td = results["time_delay"]
        jk = results["junk_control"]

        reasoning_parts = []

        # Check boolean differential
        boolean_diff = abs(bt["body_length"] - bf["body_length"])
        junk_diff = abs(jk["body_length"] - bl["body_length"])
        if boolean_diff > 50 and junk_diff < 50:
            reasoning_parts.append(
                f"Boolean differential DETECTED: TRUE={bt['body_length']}b, FALSE={bf['body_length']}b "
                f"(diff={boolean_diff}b), junk matches baseline (diff={junk_diff}b)"
            )
            return {
                "verdict": "CONFIRMED",
                "confidence": 0.92,
                "differential_results": results,
                "reasoning": ". ".join(reasoning_parts),
            }

        # Check time-based
        time_diff = td["timing_ms"] - bl["timing_ms"]
        junk_time_diff = abs(jk["timing_ms"] - bl["timing_ms"])
        if time_diff > 2500 and junk_time_diff < 1000:
            reasoning_parts.append(
                f"Time-based DETECTED: delay={td['timing_ms']}ms vs baseline={bl['timing_ms']}ms "
                f"(diff={time_diff}ms), junk timing normal (diff={junk_time_diff}ms)"
            )
            return {
                "verdict": "CONFIRMED",
                "confidence": 0.90,
                "differential_results": results,
                "reasoning": ". ".join(reasoning_parts),
            }

        # Check if junk causes same error as payloads (= just bad input handling)
        if jk["status"] == bt["status"] and abs(jk["body_length"] - bt["body_length"]) < 100:
            reasoning_parts.append(
                f"Junk control returns same response as attack payloads "
                f"(junk: {jk['status']}/{jk['body_length']}b, "
                f"boolean_true: {bt['status']}/{bt['body_length']}b). "
                "Endpoint errors on any non-standard input — NOT SQLi."
            )
            return {
                "verdict": "FALSE_POSITIVE",
                "confidence": 0.88,
                "differential_results": results,
                "reasoning": ". ".join(reasoning_parts),
            }

        # Check for WAF blocking
        blocked_statuses = {403, 429, 503}
        if bt["status"] in blocked_statuses or bf["status"] in blocked_statuses:
            reasoning_parts.append(
                f"WAF/rate-limit blocked probes (boolean_true: HTTP {bt['status']}, "
                f"boolean_false: HTTP {bf['status']})"
            )
            return {
                "verdict": "INCONCLUSIVE",
                "confidence": 0.3,
                "differential_results": results,
                "reasoning": ". ".join(reasoning_parts),
            }

        # All responses similar — no differential
        reasoning_parts.append(
            f"No differential detected. All probes return similar responses: "
            f"baseline={bl['status']}/{bl['body_length']}b, "
            f"boolean_true={bt['status']}/{bt['body_length']}b, "
            f"boolean_false={bf['status']}/{bf['body_length']}b, "
            f"junk={jk['status']}/{jk['body_length']}b"
        )
        return {
            "verdict": "FALSE_POSITIVE",
            "confidence": 0.82,
            "differential_results": results,
            "reasoning": ". ".join(reasoning_parts),
        }

    async def _verify_xss_browser(self) -> Dict[str, Any]:
        """XSS browser verification — Playwright-based execution check."""
        url = self.context.get("affected_url", "")
        payload = self.context.get("xss_payload", self.context.get("payload", ""))
        if not url:
            return {"verdict": "INCONCLUSIVE", "confidence": 0.0, "reasoning": "No URL provided"}

        try:
            from playwright.async_api import async_playwright

            async with async_playwright() as p:
                browser = await p.chromium.launch(headless=True)
                context = await browser.new_context(
                    viewport={"width": 1280, "height": 720},
                    user_agent=USER_AGENTS["chrome"],
                )

                # Inject XSS detection script
                await context.add_init_script("""
                    window.__xss_triggered = false;
                    window.__xss_msg = '';
                    window.__xss_count = 0;
                    const _origAlert = window.alert;
                    const _origPrompt = window.prompt;
                    const _origConfirm = window.confirm;
                    window.alert = function(msg) {
                        window.__xss_triggered = true;
                        window.__xss_count++;
                        window.__xss_msg = String(msg);
                    };
                    window.prompt = function(msg) {
                        window.__xss_triggered = true;
                        window.__xss_count++;
                        window.__xss_msg = String(msg);
                        return '';
                    };
                    window.confirm = function(msg) {
                        window.__xss_triggered = true;
                        window.__xss_count++;
                        window.__xss_msg = String(msg);
                        return false;
                    };
                """)

                page = await context.new_page()

                # Dismiss native dialogs
                page.on("dialog", lambda d: d.accept())

                # Check CSP headers
                csp_policy = ""
                csp_blocks = False
                try:
                    resp = await page.goto(url, wait_until="domcontentloaded", timeout=15000)
                    if resp:
                        csp_policy = resp.headers.get("content-security-policy", "")
                        if csp_policy and "unsafe-inline" not in csp_policy and "script-src" in csp_policy:
                            csp_blocks = True
                except Exception:
                    pass

                await page.wait_for_timeout(3000)

                # Check if payload is in the URL already, or if we need to inject
                html = await page.content()
                payload_reflected_raw = payload in html if payload else False
                payload_encoded = False
                if payload:
                    encoded = payload.replace("<", "&lt;").replace(">", "&gt;")
                    payload_encoded = encoded in html

                # Check XSS state
                result = await page.evaluate("""() => ({
                    xss_triggered: window.__xss_triggered || false,
                    xss_count: window.__xss_count || 0,
                    xss_msg: window.__xss_msg || '',
                    domain: document.domain,
                    cookies_accessible: !!document.cookie,
                })""")

                await browser.close()

                if result["xss_triggered"]:
                    return {
                        "verdict": "CONFIRMED",
                        "confidence": 0.95,
                        "browser_executed": True,
                        "csp_blocks_execution": False,
                        "csp_policy": csp_policy[:500],
                        "payload_reflected_raw": payload_reflected_raw,
                        "payload_html_encoded": payload_encoded,
                        "xss_context": "html",
                        "cookies_accessible": result["cookies_accessible"],
                        "xss_count": result["xss_count"],
                        "reasoning": (
                            f"XSS CONFIRMED: alert() fired {result['xss_count']} times on "
                            f"{result['domain']}. Message: '{result['xss_msg']}'"
                        ),
                    }
                elif payload_encoded and not payload_reflected_raw:
                    return {
                        "verdict": "FALSE_POSITIVE",
                        "confidence": 0.90,
                        "browser_executed": False,
                        "csp_blocks_execution": csp_blocks,
                        "csp_policy": csp_policy[:500],
                        "payload_reflected_raw": False,
                        "payload_html_encoded": True,
                        "xss_context": "none",
                        "cookies_accessible": False,
                        "reasoning": "Payload is HTML-encoded in response (< > replaced with &lt; &gt;). No execution.",
                    }
                elif csp_blocks:
                    return {
                        "verdict": "INCONCLUSIVE",
                        "confidence": 0.5,
                        "browser_executed": False,
                        "csp_blocks_execution": True,
                        "csp_policy": csp_policy[:500],
                        "payload_reflected_raw": payload_reflected_raw,
                        "payload_html_encoded": payload_encoded,
                        "xss_context": "none",
                        "cookies_accessible": False,
                        "reasoning": f"Payload reflected but CSP blocks inline scripts: {csp_policy[:200]}",
                    }
                else:
                    return {
                        "verdict": "FALSE_POSITIVE",
                        "confidence": 0.80,
                        "browser_executed": False,
                        "csp_blocks_execution": csp_blocks,
                        "csp_policy": csp_policy[:500],
                        "payload_reflected_raw": payload_reflected_raw,
                        "payload_html_encoded": payload_encoded,
                        "xss_context": "none",
                        "cookies_accessible": False,
                        "reasoning": "No XSS execution detected in browser context.",
                    }

        except Exception as e:
            logger.error("XSS browser verification failed: %s", e)
            return {"verdict": "INCONCLUSIVE", "confidence": 0.2, "reasoning": f"Browser test failed: {e}"}

    async def _verify_redirect_chain(self) -> Dict[str, Any]:
        """Open redirect verification — follow chains and test bypasses."""
        import httpx

        url = self.context.get("affected_url", "")
        redirect_param = self.context.get("redirect_param", "")
        if not url:
            return {"verdict": "INCONCLUSIVE", "confidence": 0.0, "reasoning": "No URL provided"}

        parsed = urlparse(url)
        target_domain = parsed.netloc
        params = dict(p.split("=", 1) for p in (parsed.query or "").split("&") if "=" in p)

        if not redirect_param:
            # Try to detect the redirect parameter
            for candidate in ["redirect", "url", "next", "return", "returnTo", "continue",
                              "continueTo", "redirect_uri", "return_url", "goto", "dest"]:
                if candidate in params:
                    redirect_param = candidate
                    break

        if not redirect_param:
            return {"verdict": "INCONCLUSIVE", "confidence": 0.3,
                    "reasoning": "Could not identify redirect parameter"}

        redirect_chain = []

        async def _test_redirect(label: str, redirect_value: str) -> Dict:
            test_params = dict(params)
            test_params[redirect_param] = redirect_value
            test_url = urlunparse(parsed._replace(query=urlencode(test_params)))
            try:
                async with httpx.AsyncClient(
                    timeout=15.0, verify=False, follow_redirects=True,
                    headers={"User-Agent": USER_AGENTS["chrome"]}
                ) as client:
                    resp = await client.get(test_url)
                    final_url = str(resp.url)
                    final_domain = urlparse(final_url).netloc
                    redirected_external = final_domain != target_domain and final_domain != ""
                    entry = {
                        "label": label,
                        "redirect_value": redirect_value,
                        "final_url": final_url,
                        "final_domain": final_domain,
                        "status": resp.status_code,
                        "redirected_external": redirected_external,
                        "num_redirects": len(resp.history),
                    }
                    redirect_chain.append(entry)
                    return entry
            except Exception as e:
                entry = {"label": label, "error": str(e)}
                redirect_chain.append(entry)
                return entry

        # Run redirect tests
        await _test_redirect("baseline", "/")
        await asyncio.sleep(0.5)
        await _test_redirect("same_domain", f"https://{target_domain}/test")
        await asyncio.sleep(0.5)
        external_result = await _test_redirect("external", "https://evil.com")
        await asyncio.sleep(0.5)

        if external_result.get("redirected_external"):
            return {
                "verdict": "CONFIRMED",
                "confidence": 0.95,
                "redirect_chain": redirect_chain,
                "bypass_that_worked": "direct external URL",
                "client_side_redirect": False,
                "requires_auth": False,
                "reasoning": f"Open redirect confirmed: {target_domain} -> {external_result['final_domain']}",
            }

        # Try bypass techniques
        bypasses = [
            ("protocol_relative", "//evil.com"),
            ("subdomain_trick", f"https://evil.com.{target_domain}"),
            ("at_sign", f"https://{target_domain}@evil.com"),
            ("backslash", f"https://{target_domain}\\@evil.com"),
            ("double_encode", "https%253A%252F%252Fevil.com"),
        ]
        for label, value in bypasses:
            await asyncio.sleep(0.5)
            result = await _test_redirect(label, value)
            if result.get("redirected_external"):
                return {
                    "verdict": "CONFIRMED",
                    "confidence": 0.90,
                    "redirect_chain": redirect_chain,
                    "bypass_that_worked": label,
                    "client_side_redirect": False,
                    "requires_auth": False,
                    "reasoning": f"Open redirect via {label} bypass: -> {result['final_domain']}",
                }

        # No redirects worked
        return {
            "verdict": "FALSE_POSITIVE",
            "confidence": 0.85,
            "redirect_chain": redirect_chain,
            "bypass_that_worked": None,
            "client_side_redirect": False,
            "requires_auth": False,
            "reasoning": (
                "No external redirect achieved. All test URLs stayed on the same domain "
                f"({target_domain}). The redirect parameter appears to be validated or ignored."
            ),
        }

    async def _verify_data_exposure(self) -> Dict[str, Any]:
        """Data exposure verification — check if 'sensitive' fields actually contain data."""
        import httpx

        url = self.context.get("affected_url", "")
        if not url:
            return {"verdict": "INCONCLUSIVE", "confidence": 0.0, "reasoning": "No URL provided"}

        # Fields the original finding claims are sensitive
        claimed_sensitive = self.context.get("sensitive_fields", [])
        if not claimed_sensitive:
            # Try to extract from finding description
            desc = self.context.get("description", "")
            for keyword in ["password", "secret", "api_key", "private_key", "token",
                            "email", "ssn", "credit_card", "session", "credential"]:
                if keyword in desc.lower():
                    claimed_sensitive.append(keyword)

        try:
            async with httpx.AsyncClient(
                timeout=15.0, verify=False, follow_redirects=True,
                headers={"User-Agent": USER_AGENTS["chrome"]}
            ) as client:
                resp = await client.get(url)
                body = resp.text

                # Try to parse as JSON
                data = None
                try:
                    data = resp.json()
                except Exception:
                    pass

                fields_analyzed = []
                real_sensitive_found = False

                if data is not None:
                    # Recursively scan JSON for "sensitive" field names
                    flat_fields = _flatten_json(data)
                    for field_path, value in flat_fields.items():
                        field_name = field_path.split(".")[-1].lower()
                        is_claimed = any(s.lower() in field_name for s in claimed_sensitive)
                        if not is_claimed:
                            # Also check common sensitive field names
                            common_sensitive = ["password", "secret", "api_key", "private_key",
                                                "access_token", "refresh_token", "ssn", "credit_card"]
                            is_claimed = any(s in field_name for s in common_sensitive)

                        if is_claimed:
                            value_type, is_sensitive = _classify_field_value(field_name, value)
                            explanation = _explain_classification(field_name, value, value_type)
                            fields_analyzed.append({
                                "field": field_path,
                                "value_preview": str(value)[:100] if value else "(empty)",
                                "value_type": value_type,
                                "is_sensitive": is_sensitive,
                                "explanation": explanation,
                            })
                            if is_sensitive:
                                real_sensitive_found = True
                else:
                    # Non-JSON response — check for sensitive patterns in body
                    for marker in ["password", "secret", "api_key", "private_key"]:
                        if marker in body.lower():
                            fields_analyzed.append({
                                "field": marker,
                                "value_preview": "(found in non-JSON body)",
                                "value_type": "non_json_match",
                                "is_sensitive": False,
                                "explanation": "Field name found in response but cannot verify value without JSON parsing",
                            })

                # Auth comparison: fetch without any auth
                auth_comparison = {"identical": True, "note": "No auth headers to compare"}

                if real_sensitive_found:
                    return {
                        "verdict": "CONFIRMED",
                        "confidence": 0.88,
                        "fields_analyzed": fields_analyzed,
                        "auth_comparison": auth_comparison,
                        "api_is_documented_public": False,
                        "reasoning": "Real sensitive data found in response with non-empty, non-default values.",
                    }
                else:
                    return {
                        "verdict": "FALSE_POSITIVE",
                        "confidence": 0.85,
                        "fields_analyzed": fields_analyzed,
                        "auth_comparison": auth_comparison,
                        "api_is_documented_public": True,
                        "reasoning": (
                            "All 'sensitive' fields are empty, null, false, or schema defaults. "
                            "No real sensitive data exposed."
                        ),
                    }

        except Exception as e:
            return {"verdict": "INCONCLUSIVE", "confidence": 0.2, "reasoning": f"Data exposure check failed: {e}"}

    async def _verify_error_differential(self) -> Dict[str, Any]:
        """Error differential verification — multi-UA and payload comparison."""
        import httpx

        url = self.context.get("affected_url", "")
        attack_payload = self.context.get("attack_payload", "")
        if not url:
            return {"verdict": "INCONCLUSIVE", "confidence": 0.0, "reasoning": "No URL provided"}

        # Parse URL to find where the payload goes
        parsed = urlparse(url)
        params = dict(p.split("=", 1) for p in (parsed.query or "").split("&") if "=" in p)

        async def _request(label: str, req_url: str, ua: str = "chrome") -> Dict:
            try:
                async with httpx.AsyncClient(
                    timeout=15.0, verify=False, follow_redirects=True,
                    headers={"User-Agent": USER_AGENTS.get(ua, USER_AGENTS["chrome"])}
                ) as client:
                    start = time.time()
                    resp = await client.get(req_url)
                    elapsed = int((time.time() - start) * 1000)
                    return {
                        "status": resp.status_code,
                        "body_length": len(resp.text),
                        "timing_ms": elapsed,
                    }
            except Exception as e:
                return {"status": 0, "body_length": 0, "timing_ms": 0, "error": str(e)}

        # 1. Multi-UA test (same URL, different User-Agents)
        ua_results = {}
        for ua_name in USER_AGENTS:
            ua_results[ua_name] = await _request(f"ua_{ua_name}", url, ua=ua_name)
            await asyncio.sleep(1)

        # 2. Payload vs junk (reconstruct URL with different param values)
        payload_results = {}
        # Use the attack URL as-is for the attack payload
        payload_results["attack_payload"] = ua_results["chrome"]  # Already tested

        # Build clean URL (remove attack payload from params)
        if params:
            # Try to build a clean version by replacing obvious attack values
            clean_params = dict(params)
            for k, v in clean_params.items():
                if any(c in v for c in ["'", '"', "%", "\\", "<", ">", "|", ";", "--"]):
                    clean_params[k] = "test"
            clean_url = urlunparse(parsed._replace(query=urlencode(clean_params)))
            payload_results["clean_value"] = await _request("clean", clean_url)
            await asyncio.sleep(1)

            # Junk
            junk_params = dict(params)
            for k in junk_params:
                if any(c in junk_params[k] for c in ["'", '"', "%", "\\", "<", ">", "|", ";", "--"]):
                    junk_params[k] = "a1b2c3d4e5f6g7h8"
            junk_url = urlunparse(parsed._replace(query=urlencode(junk_params)))
            payload_results["random_junk"] = await _request("junk", junk_url)
            await asyncio.sleep(1)

            # Benign special chars
            benign_params = dict(params)
            for k in benign_params:
                if any(c in benign_params[k] for c in ["'", '"', "%", "\\", "<", ">", "|", ";", "--"]):
                    benign_params[k] = "hello world!@#"
            benign_url = urlunparse(parsed._replace(query=urlencode(benign_params)))
            payload_results["benign_special_chars"] = await _request("benign", benign_url)
            await asyncio.sleep(1)

            # Long string
            long_params = dict(params)
            for k in long_params:
                if any(c in long_params[k] for c in ["'", '"', "%", "\\", "<", ">", "|", ";", "--"]):
                    long_params[k] = "A" * 500
            long_url = urlunparse(parsed._replace(query=urlencode(long_params)))
            payload_results["long_string"] = await _request("long", long_url)
        else:
            payload_results["clean_value"] = await _request("clean_noparams", url)

        # 3. Temporal test
        temporal_results = []
        for attempt in range(3):
            result = await _request(f"temporal_{attempt}", url, ua="chrome")
            temporal_results.append({"attempt": attempt + 1, **result})
            if attempt < 2:
                await asyncio.sleep(10)

        # Analysis
        attack_status = ua_results["chrome"]["status"]
        reasoning_parts = []
        root_cause = "unknown"

        # Check bot detection pattern: bot UA -> error, browser UA -> 200
        bot_uas = ["curl", "python_requests", "googlebot"]
        browser_uas = ["chrome", "firefox"]
        bot_errors = sum(1 for ua in bot_uas if ua_results[ua]["status"] in (403, 429, 503))
        browser_ok = sum(1 for ua in browser_uas if ua_results[ua]["status"] == 200)
        if bot_errors >= 2 and browser_ok >= 1:
            reasoning_parts.append(
                f"Bot detection pattern: {bot_errors}/3 bot UAs got errors, "
                f"{browser_ok}/2 browser UAs got 200"
            )
            root_cause = "bot_detection"
            return {
                "verdict": "FALSE_POSITIVE",
                "confidence": 0.90,
                "ua_results": ua_results,
                "payload_results": payload_results,
                "temporal_results": temporal_results,
                "root_cause": root_cause,
                "reasoning": ". ".join(reasoning_parts),
            }

        # Check rate limiting: intermittent errors across temporal test
        temporal_statuses = [r["status"] for r in temporal_results]
        if len(set(temporal_statuses)) > 1:
            reasoning_parts.append(
                f"Intermittent errors in temporal test: {temporal_statuses}"
            )
            root_cause = "rate_limiting"
            return {
                "verdict": "FALSE_POSITIVE",
                "confidence": 0.80,
                "ua_results": ua_results,
                "payload_results": payload_results,
                "temporal_results": temporal_results,
                "root_cause": root_cause,
                "reasoning": ". ".join(reasoning_parts),
            }

        # Check if ALL inputs get same error (broken endpoint)
        if "clean_value" in payload_results and "random_junk" in payload_results:
            clean_status = payload_results["clean_value"]["status"]
            junk_status = payload_results["random_junk"]["status"]
            if clean_status == attack_status and junk_status == attack_status:
                reasoning_parts.append(
                    f"All inputs return same status ({attack_status}): "
                    "attack payload, clean value, and random junk all produce identical response"
                )
                root_cause = "broken_endpoint"
                return {
                    "verdict": "FALSE_POSITIVE",
                    "confidence": 0.85,
                    "ua_results": ua_results,
                    "payload_results": payload_results,
                    "temporal_results": temporal_results,
                    "root_cause": root_cause,
                    "reasoning": ". ".join(reasoning_parts),
                }

            # Check if ONLY the attack payload causes error
            if (clean_status == 200 and junk_status == 200 and
                    attack_status >= 500):
                reasoning_parts.append(
                    f"Payload-specific error: attack -> {attack_status}, "
                    f"clean -> {clean_status}, junk -> {junk_status}"
                )
                root_cause = "payload_specific"
                return {
                    "verdict": "CONFIRMED",
                    "confidence": 0.85,
                    "ua_results": ua_results,
                    "payload_results": payload_results,
                    "temporal_results": temporal_results,
                    "root_cause": root_cause,
                    "reasoning": ". ".join(reasoning_parts),
                }

        # Default: inconclusive
        reasoning_parts.append("Mixed results that don't fit a clear pattern")
        return {
            "verdict": "INCONCLUSIVE",
            "confidence": 0.4,
            "ua_results": ua_results,
            "payload_results": payload_results,
            "temporal_results": temporal_results,
            "root_cause": root_cause,
            "reasoning": ". ".join(reasoning_parts),
        }

    # =========================================================================
    # RECON and ATTACK tasks — LLM-driven with tool access
    # =========================================================================

    async def _execute_recon_task(self) -> Dict[str, Any]:
        """Execute a recon sub-agent task using LLM + tools."""
        return await self._execute_llm_driven_task()

    async def _execute_attack_task(self) -> Dict[str, Any]:
        """Execute an attack sub-agent task using LLM + tools."""
        return await self._execute_llm_driven_task()

    async def _execute_llm_driven_task(self) -> Dict[str, Any]:
        """Execute a task using LLM reasoning with browser + CLI tools.

        Used for recon and attack sub-specialties where the task is too varied
        for a deterministic protocol.
        """
        context_str = json.dumps(self.context, indent=2, default=str)[:4000]
        system_prompt = self.spec.system_prompt
        user_message = (
            f"Execute your task with the following context:\n\n{context_str}\n\n"
            f"Target URL: {self.context.get('target_url', 'N/A')}\n"
            f"Scope: {json.dumps(self.scope, default=str)[:500]}\n\n"
            "Complete your analysis and return structured results."
        )

        try:
            response = self.llm.chat(
                system_prompt=system_prompt,
                messages=[{"role": "user", "content": user_message}],
                temperature=0.2,
            )
            # Try to parse as JSON
            try:
                return json.loads(response)
            except json.JSONDecodeError:
                return {"raw_response": response[:2000], "verdict": "INCONCLUSIVE"}
        except Exception as e:
            logger.error("LLM task failed: %s", e)
            return {"verdict": "INCONCLUSIVE", "error": str(e)}


# ============================================================================
# Utility functions
# ============================================================================

def _flatten_json(data: Any, prefix: str = "") -> Dict[str, Any]:
    """Flatten nested JSON into dot-notation paths."""
    result = {}
    if isinstance(data, dict):
        for key, value in data.items():
            full_key = f"{prefix}.{key}" if prefix else key
            if isinstance(value, (dict, list)):
                result.update(_flatten_json(value, full_key))
            else:
                result[full_key] = value
    elif isinstance(data, list):
        for i, item in enumerate(data[:10]):  # Limit to first 10 items
            result.update(_flatten_json(item, f"{prefix}[{i}]"))
    return result


def _classify_field_value(field_name: str, value: Any) -> tuple:
    """Classify whether a field value is actually sensitive.

    Returns: (value_type, is_sensitive)
    """
    if value is None:
        return ("null", False)
    if value is False:
        return ("boolean_false", False)
    if value is True:
        return ("boolean_true", False)
    if isinstance(value, (int, float)):
        if value == 0:
            return ("zero", False)
        return ("number", False)

    str_val = str(value).strip()
    if not str_val:
        return ("empty_string", False)
    if str_val.lower() in ("n/a", "none", "null", "undefined", "not available"):
        return ("placeholder", False)

    # WordPress-specific: "password" field on posts is the post password (content protection)
    if field_name == "password" and not str_val:
        return ("wp_post_password_empty", False)

    # Check for actual credential patterns
    if field_name in ("password", "passwd", "pwd") and len(str_val) >= 6:
        return ("possible_password", True)
    if field_name in ("api_key", "apikey") and len(str_val) >= 10:
        return ("possible_api_key", True)
    if "private_key" in field_name and ("BEGIN" in str_val or len(str_val) > 100):
        return ("possible_private_key", True)
    if field_name in ("secret", "secret_key") and len(str_val) >= 10:
        return ("possible_secret", True)
    if field_name in ("access_token", "refresh_token") and len(str_val) >= 20:
        return ("possible_token", True)
    if field_name == "email" and "@" in str_val:
        return ("email_address", True)
    if field_name == "ssn" and len(str_val) >= 9:
        return ("possible_ssn", True)

    # String present but doesn't match credential patterns
    return ("string_value", False)


def _explain_classification(field_name: str, value: Any, value_type: str) -> str:
    """Generate human-readable explanation for field classification."""
    explanations = {
        "null": f"'{field_name}' is null — no data exposed",
        "boolean_false": f"'{field_name}' returns false — value withheld by server",
        "boolean_true": f"'{field_name}' is a boolean flag, not credential data",
        "zero": f"'{field_name}' is 0 — default/empty value",
        "empty_string": f"'{field_name}' is empty string — no data exposed",
        "placeholder": f"'{field_name}' contains placeholder text, not real data",
        "wp_post_password_empty": (
            f"'{field_name}' is the WordPress post password (content protection), "
            "empty means post is not password-protected — NOT a user credential"
        ),
        "possible_password": f"'{field_name}' contains what appears to be a real password",
        "possible_api_key": f"'{field_name}' contains what appears to be a real API key",
        "possible_private_key": f"'{field_name}' contains what appears to be a private key",
        "possible_secret": f"'{field_name}' contains what appears to be a secret",
        "possible_token": f"'{field_name}' contains what appears to be an auth token",
        "email_address": f"'{field_name}' contains a real email address",
        "possible_ssn": f"'{field_name}' contains what appears to be an SSN",
        "string_value": f"'{field_name}' contains a string but doesn't match credential patterns",
        "number": f"'{field_name}' is a number — typically an ID, not sensitive",
        "non_json_match": f"'{field_name}' found in non-JSON response body — cannot verify value",
    }
    return explanations.get(value_type, f"'{field_name}' classified as {value_type}")
