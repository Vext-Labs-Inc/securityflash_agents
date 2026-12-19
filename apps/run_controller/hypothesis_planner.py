"""HypothesisPlanner — Opus-powered hypothesis generation from recon data.

Generates prioritized vulnerability hypotheses across 8 hunting categories
(logic, api, race, crypto, chain, second-order, supply-chain, rce). Each
hypothesis is a falsifiable prediction that a short-lived worker pod can
test in 5-10 minutes.

Called by RunController._stage_attack_v89() at the PLANNING→ATTACK transition.

Reuses:
  - HYPOTHESIS_GENERATION_PROMPT from hunter_agent.py
  - Hunting mode prompts from hunting_specializations.py
  - Hypothesis dataclass from hunter_agent.py
  - PatternLibrary from pattern_library.py
"""
import json
import logging
import os
from typing import Any, Dict, List, Optional

from apps.zeroday_hunter.hunter_agent import (
    HYPOTHESIS_GENERATION_PROMPT,
    Hypothesis,
)
from apps.zeroday_hunter.hunting_specializations import (
    HUNTING_MODE_PROMPTS,
    HUNTING_MODE_ROTATION,
)

logger = logging.getLogger(__name__)

# Severity weights for prioritization (higher = more urgent)
_SEVERITY_WEIGHT = {"critical": 4, "high": 3, "medium": 2, "low": 1}

# Mode-specific max hypotheses per category (total ~120)
_PER_MODE_HYPOTHESES = {
    "zd_logic_hunter": 30,          # IDOR, auth bypass — highest value
    "zd_rce_hunter": 20,            # RCE, deserialization, SSTI, cmd injection
    "zd_api_hunter": 30,            # Mass assignment, BOPLA
    "zd_chain_hunter": 15,          # Multi-step chains — requires full chain proof
    "zd_supply_chain_hunter": 20,   # Dep confusion, typosquatting, transitive CVE
    "zd_race_hunter": 25,           # TOCTOU, double-spend
    "zd_crypto_hunter": 25,         # JWT, session
    "zd_second_order": 25,          # Stored injection, second-order
}


class HypothesisPlanner:
    """Generates prioritized vulnerability hypotheses from recon data.

    Uses Opus for deep reasoning. Outputs a Redis-backed hypothesis queue
    consumed by the coordinator loop in RunController._stage_attack_v89().
    """

    QUEUE_KEY_PREFIX = "hyp_queue:"

    # v104b: DSPy-style prompt variant tracking — weight toward variants that produce findings
    PROMPT_VARIANTS = {
        "aggressive": "Test immediately with the most impactful payload. Go for maximum severity.",
        "methodical": "First enumerate, then probe, then confirm, then exploit. Follow the 4-step chain.",
        "creative": "Think like an attacker who has never seen this app before. What would surprise the defenders?",
    }

    def __init__(self, llm_provider, redis_client, run_id: str):
        self._llm = llm_provider
        self._redis = redis_client
        self._run_id = run_id
        self._queue_key = f"{self.QUEUE_KEY_PREFIX}{run_id}"
        # Load variant effectiveness from client_memory (if available)
        self._variant_weights = {"aggressive": 0.33, "methodical": 0.34, "creative": 0.33}
        try:
            if redis_client:
                stored = redis_client.get(f"prompt_variant_weights:{run_id}")
                if stored:
                    import json as _json
                    self._variant_weights = _json.loads(stored)
        except Exception:
            pass

    def generate_hypotheses(
        self,
        attack_surface: Optional[Dict[str, Any]],
        technologies: List[str],
        past_findings: List[Dict[str, Any]],
        cross_target_patterns: List[Any],
        target_classification: Optional[str] = None,
        target_url: str = "",
        max_hypotheses: int = 160,
        effectiveness_data: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Generate hypotheses across all 8 hunting categories.

        Calls Opus once per category, each generating 10-30 hypotheses.
        Ingests SAST leads as additional hypotheses. Deduplicates, prioritizes
        by severity x testability, and pushes to Redis.

        Returns: number of hypotheses queued.
        """
        # Build recon data summary from attack surface
        recon_data = self._format_attack_surface(attack_surface, target_url)

        # Format cross-target patterns
        pattern_context = self._format_patterns(cross_target_patterns)

        # Format past findings context (avoid FPs, regression test validated)
        past_context = self._format_past_findings(past_findings)

        # Format effectiveness context from prior runs (Phase 3)
        effectiveness_context = ""
        if effectiveness_data and effectiveness_data.get("summary"):
            effectiveness_context = effectiveness_data["summary"]

        all_hypotheses: List[Hypothesis] = []

        # Dynamic mode allocation: adjust per-mode budget based on prior hit rates
        mode_budgets = self._allocate_mode_budgets(effectiveness_data, max_hypotheses)

        # v102: Stream hypotheses to Redis after EACH mode so workers can start
        # immediately instead of waiting for all 8 modes to complete (~15 min).
        # The RunController polls the queue and spawns workers in parallel.
        modes_completed = 0

        for mode in HUNTING_MODE_ROTATION:
            mode_max = mode_budgets.get(mode, _PER_MODE_HYPOTHESES.get(mode, 12))

            try:
                hypotheses = self._generate_for_mode(
                    mode=mode,
                    target_url=target_url,
                    technologies=technologies,
                    recon_data=recon_data,
                    pattern_context=pattern_context,
                    past_context=past_context,
                    max_hypotheses=mode_max,
                    effectiveness_context=effectiveness_context,
                )
                # Tag each hypothesis with its source mode
                for h in hypotheses:
                    h.hunting_mode = mode
                all_hypotheses.extend(hypotheses)
                modes_completed += 1
                logger.info(
                    "[%s] Mode %s: generated %d hypotheses",
                    self._run_id[:8], mode, len(hypotheses),
                )

                # v102: Flush to Redis after first mode so workers start immediately.
                # Then flush after every 2nd mode to keep the queue fed.
                if modes_completed == 1 or modes_completed % 2 == 0:
                    batch = self._deduplicate(hypotheses)
                    batch = self._prioritize(batch)
                    self._push_to_queue(batch)
                    logger.info(
                        "[%s] Early flush: pushed %d hypotheses to queue (mode %d/%d)",
                        self._run_id[:8], len(batch), modes_completed, len(HUNTING_MODE_ROTATION),
                    )

            except Exception as e:
                logger.error(
                    "[%s] Mode %s hypothesis generation failed: %s",
                    self._run_id[:8], mode, e,
                )

        # Bridge SAST leads into hypotheses (white-box → black-box confirmation)
        try:
            sast_hypotheses = self._ingest_sast_leads(technologies, target_url)
            if sast_hypotheses:
                all_hypotheses.extend(sast_hypotheses)
                logger.info(
                    "[%s] SAST bridge: %d leads converted to hypotheses",
                    self._run_id[:8], len(sast_hypotheses),
                )
        except Exception as e:
            logger.warning("[%s] SAST bridge failed (non-fatal): %s", self._run_id[:8], e)

        if not all_hypotheses:
            logger.warning("[%s] No hypotheses generated across any mode", self._run_id[:8])
            return 0

        # v99: Validate endpoints against recon data — filter hallucinated endpoints
        validated = self._validate_against_recon(all_hypotheses, attack_surface, target_url)
        if len(validated) < len(all_hypotheses):
            logger.info(
                "[%s] v99: Filtered %d hallucinated endpoints (%d → %d)",
                self._run_id[:8], len(all_hypotheses) - len(validated),
                len(all_hypotheses), len(validated),
            )
        all_hypotheses = validated

        # Deduplicate by endpoint + vuln_type
        deduped = self._deduplicate(all_hypotheses)

        # Prioritize: severity x testability
        prioritized = self._prioritize(deduped)

        # Cap at max and push to Redis queue
        final = prioritized[:max_hypotheses]
        self._push_to_queue(final)

        logger.info(
            "[%s] Hypothesis generation complete: %d generated, %d deduped, %d queued",
            self._run_id[:8], len(all_hypotheses), len(deduped), len(final),
        )
        return len(final)

    def _generate_for_mode(
        self,
        mode: str,
        target_url: str,
        technologies: List[str],
        recon_data: str,
        pattern_context: str,
        past_context: str,
        max_hypotheses: int,
        effectiveness_context: str = "",
    ) -> List[Hypothesis]:
        """Generate hypotheses for a single hunting mode via Opus."""
        # Build the prompt using the hunter's generation template
        prompt = HYPOTHESIS_GENERATION_PROMPT.format(
            max_hypotheses=max_hypotheses,
            target_url=target_url,
            technologies=", ".join(str(t) for t in technologies) if technologies else "unknown",
            hunting_mode=mode,
            recon_data=recon_data[:6000],
            pattern_context=pattern_context[:2000],
        )

        # Immunefi constraint: supply chain mode on DeFi targets must be browser-only
        if mode == "zd_supply_chain_hunter" and self._detect_immunefi(target_url, technologies):
            prompt += (
                "\n\nIMMUNEFI CONSTRAINT: This is an Immunefi/DeFi target. "
                "DO NOT use CLI tools (npm, pip, go, trivy, etc.). "
                "All supply chain analysis MUST be done through browser-based source code review only. "
                "Browse GitHub repos, read package.json/requirements.txt/go.mod in browser, "
                "check package registries via browser. No shell commands."
            )

        # v99: Require specific, actionable test procedures
        prompt += """

TEST PROCEDURE QUALITY RULES (CRITICAL):
- Each test_procedure MUST include the EXACT URL to test (from recon data, not invented)
- Include EXACT payload values or parameter names to send
- Describe the EXPECTED response that confirms the vulnerability
- Describe how to distinguish true positive from false positive
- Do NOT generate vague procedures like "test the endpoint for injection"
- Example good procedure: "1. POST /api/checkout/calculate with body {product_id: 1, quantity: -1, price: 0.01}. 2. Compare response total with normal request {quantity: 1}. 3. CONFIRMED if total differs from expected price * quantity."
"""

        # Add past findings context if available
        if past_context:
            prompt += f"\n\nPAST FINDINGS (avoid false positive patterns, regression test validated):\n{past_context[:1500]}"

        # Add effectiveness context from prior runs (Phase 3)
        if effectiveness_context:
            prompt += f"\n\n{effectiveness_context[:2000]}"

        response = self._llm.chat(
            system_prompt=(
                "You are a zero-day vulnerability researcher. "
                f"Hunting mode: {mode}. Return ONLY valid JSON."
            ),
            messages=[{"role": "user", "content": prompt}],
            temperature=0.4,
        )

        parsed = _parse_json_response(response)
        raw_hypotheses = parsed.get("hypotheses", [])

        hypotheses = []
        for h in raw_hypotheses[:max_hypotheses]:
            hyp = Hypothesis(
                target_endpoint=h.get("endpoint", ""),
                vuln_type=h.get("vuln_type", "unknown"),
                reasoning=h.get("reasoning", ""),
                test_procedure=h.get("test_procedure", ""),
                severity=h.get("severity", "medium"),
            )
            if hyp.target_endpoint and hyp.vuln_type:
                hypotheses.append(hyp)

        return hypotheses

    def _deduplicate(self, hypotheses: List[Hypothesis]) -> List[Hypothesis]:
        """Remove duplicate hypotheses (same endpoint + vuln_type).

        Also caps standalone redirect hypotheses to max 2 total.
        """
        seen = set()
        deduped = []
        redirect_count = 0
        max_redirects = 2

        for h in hypotheses:
            key = f"{h.target_endpoint}|{h.vuln_type}"
            if key in seen:
                continue
            seen.add(key)

            # Cap standalone redirect hypotheses (chains like _to_ are fine)
            vt_lower = h.vuln_type.lower()
            if "redirect" in vt_lower and "_to_" not in vt_lower:
                redirect_count += 1
                if redirect_count > max_redirects:
                    continue

            deduped.append(h)
        return deduped

    def _prioritize(self, hypotheses: List[Hypothesis]) -> List[Hypothesis]:
        """Sort by severity (critical first), then by test procedure length (shorter = easier)."""
        def score(h: Hypothesis) -> float:
            severity_score = _SEVERITY_WEIGHT.get(h.severity.lower(), 2)
            # Prefer shorter test procedures (more testable)
            testability = max(1, 100 - len(h.test_procedure))
            return severity_score * 1000 + testability

        return sorted(hypotheses, key=score, reverse=True)

    def _validate_against_recon(
        self, hypotheses: List[Hypothesis], attack_surface, target_url: str,
    ) -> List[Hypothesis]:
        """v99: Filter hypotheses targeting endpoints not found during recon.

        Keeps hypotheses where the endpoint was actually discovered, or where
        the vuln type doesn't require a specific endpoint (e.g., supply chain,
        crypto, race conditions on known pages).
        """
        if not attack_surface:
            return hypotheses  # Can't validate without recon

        # Collect known paths from attack surface
        from urllib.parse import urlparse
        known_paths = set()
        known_prefixes = set()

        endpoints = []
        if hasattr(attack_surface, "endpoints"):
            endpoints = attack_surface.endpoints or []
        elif isinstance(attack_surface, dict):
            endpoints = attack_surface.get("endpoints", [])

        for ep in endpoints:
            url = ep.url if hasattr(ep, "url") else ep.get("url", "") if isinstance(ep, dict) else ""
            if url:
                path = urlparse(url).path.rstrip("/")
                if path:
                    known_paths.add(path)
                    # Add prefix paths (e.g., /api/v1/users → /api/v1, /api)
                    parts = path.split("/")
                    for i in range(2, len(parts)):
                        known_prefixes.add("/".join(parts[:i]))

        # Also add API routes if available
        api_routes = []
        if hasattr(attack_surface, "api_routes"):
            api_routes = attack_surface.api_routes or []
        elif isinstance(attack_surface, dict):
            api_routes = attack_surface.get("api_routes", [])
        for route in api_routes:
            if isinstance(route, str) and route.startswith("/"):
                known_paths.add(route.rstrip("/"))

        if not known_paths:
            return hypotheses  # No endpoint data to validate against

        # Types that don't require specific endpoint validation
        _NO_ENDPOINT_NEEDED = {
            "dependency_confusion", "typosquatting", "transitive_cve",
            "manifest_exposure", "build_pipeline", "cors", "clickjacking",
            "subdomain_takeover", "dns_rebinding", "race_condition",
        }

        validated = []
        for h in hypotheses:
            vt_lower = h.vuln_type.lower()

            # Allow supply chain / generic vuln types without endpoint check
            if any(t in vt_lower for t in _NO_ENDPOINT_NEEDED):
                validated.append(h)
                continue

            # Parse the hypothesis endpoint
            ep = h.target_endpoint
            if not ep:
                validated.append(h)  # No endpoint specified — let worker figure it out
                continue

            ep_path = urlparse(ep).path.rstrip("/") if ep.startswith("http") else ep.split("?")[0].rstrip("/")

            # Strip template params for matching: /api/users/{id} → /api/users
            import re
            ep_clean = re.sub(r"/\{[^}]+\}", "", ep_path)

            # Match: exact path, prefix match, or cleaned prefix match
            if (ep_path in known_paths
                    or ep_clean in known_paths
                    or ep_path in known_prefixes
                    or ep_clean in known_prefixes
                    or any(ep_clean.startswith(kp) for kp in known_prefixes)):
                validated.append(h)
            else:
                logger.debug(
                    "[%s] v99: Dropping hallucinated endpoint: %s (%s)",
                    self._run_id[:8], ep, vt_lower,
                )

        # Fallback: if we filtered too aggressively, keep top 10 by severity
        if len(validated) < 5 and len(hypotheses) > 5:
            logger.info("[%s] v99: Validation too aggressive (%d/%d) — keeping top 10 unvalidated",
                        self._run_id[:8], len(validated), len(hypotheses))
            return hypotheses[:10] + validated

        return validated

    # =========================================================================
    # Dynamic Mode Allocation (Phase 3C)
    # =========================================================================

    @staticmethod
    def _allocate_mode_budgets(
        effectiveness_data: Optional[Dict[str, Any]],
        total_budget: int,
    ) -> Dict[str, int]:
        """Allocate hypothesis budget per mode proportional to prior hit rates.

        Modes with higher confirmed rates get more hypotheses.
        Every mode gets at least 10 hypotheses for exploration.
        Falls back to static allocation if no effectiveness data.
        """
        modes = list(HUNTING_MODE_ROTATION)
        min_per_mode = 10

        if not effectiveness_data or not effectiveness_data.get("mode_stats"):
            # No prior data — use static defaults
            return {m: _PER_MODE_HYPOTHESES.get(m, 12) for m in modes}

        mode_stats = effectiveness_data["mode_stats"]

        # Only use dynamic allocation if we have enough data (5+ samples per mode)
        has_enough_data = sum(
            1 for m in modes
            if m in mode_stats and mode_stats[m].get("total", 0) >= 5
        )
        if has_enough_data < 3:
            # Not enough data yet — use static defaults
            return {m: _PER_MODE_HYPOTHESES.get(m, 12) for m in modes}

        # Calculate scores: hit_rate (0-1) with a floor to ensure exploration
        scores = {}
        for m in modes:
            stats = mode_stats.get(m, {})
            hit_rate = stats.get("hit_rate", 0.0)
            # Add exploration bonus: each mode gets at least 0.05 score
            scores[m] = max(hit_rate, 0.05)

        total_score = sum(scores.values())

        # Distribute budget proportional to score, with min_per_mode floor
        reserved = min_per_mode * len(modes)
        distributable = max(0, total_budget - reserved)
        budgets = {}
        for m in modes:
            proportion = scores[m] / total_score if total_score > 0 else 1.0 / len(modes)
            budgets[m] = min_per_mode + int(distributable * proportion)

        logger.info(
            "Dynamic mode allocation: %s (total=%d)",
            {m: budgets[m] for m in modes}, sum(budgets.values()),
        )
        return budgets

    # =========================================================================
    # Redis Queue Operations
    # =========================================================================

    def _push_to_queue(self, hypotheses: List[Hypothesis]) -> None:
        """Push hypotheses to Redis list (FIFO queue)."""
        if not self._redis or not hypotheses:
            return
        pipe = self._redis.pipeline()
        for h in hypotheses:
            data = json.dumps({
                "id": h.id,
                "target_endpoint": h.target_endpoint,
                "vuln_type": h.vuln_type,
                "reasoning": h.reasoning,
                "test_procedure": h.test_procedure,
                "severity": h.severity,
                "from_pattern": h.from_pattern,
                "pattern_hash": h.pattern_hash,
                "hunting_mode": getattr(h, "hunting_mode", ""),
            })
            pipe.rpush(self._queue_key, data)
        pipe.expire(self._queue_key, 7200)  # 2h TTL
        pipe.execute()

    def get_queue_length(self) -> int:
        """Return remaining hypotheses in queue."""
        if not self._redis:
            return 0
        try:
            return self._redis.llen(self._queue_key)
        except Exception:
            return 0

    def pop_batch(self, batch_size: int = 5) -> List[Hypothesis]:
        """Pop next N hypotheses from queue."""
        if not self._redis:
            return []
        batch = []
        for _ in range(batch_size):
            raw = self._redis.lpop(self._queue_key)
            if not raw:
                break
            try:
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                data = json.loads(raw)
                hyp = Hypothesis(
                    id=data.get("id", ""),
                    target_endpoint=data.get("target_endpoint", ""),
                    vuln_type=data.get("vuln_type", "unknown"),
                    reasoning=data.get("reasoning", ""),
                    test_procedure=data.get("test_procedure", ""),
                    severity=data.get("severity", "medium"),
                    from_pattern=data.get("from_pattern", False),
                    pattern_hash=data.get("pattern_hash", ""),
                )
                hyp.hunting_mode = data.get("hunting_mode", "")
                batch.append(hyp)
            except Exception as e:
                logger.warning("[%s] Failed to parse hypothesis from queue: %s", self._run_id[:8], e)
        return batch

    def requeue(self, hypothesis: Hypothesis) -> None:
        """Re-queue a hypothesis (e.g., INCONCLUSIVE verdict, retry with refinement)."""
        if not self._redis:
            return
        data = json.dumps({
            "id": hypothesis.id,
            "target_endpoint": hypothesis.target_endpoint,
            "vuln_type": hypothesis.vuln_type,
            "reasoning": hypothesis.reasoning,
            "test_procedure": hypothesis.test_procedure,
            "severity": hypothesis.severity,
            "from_pattern": hypothesis.from_pattern,
            "pattern_hash": hypothesis.pattern_hash,
            "retried": True,
            "refinement_context": getattr(hypothesis, "refinement_context", ""),
        })
        self._redis.rpush(self._queue_key, data)

    def enqueue_priority(self, hypothesis_dict: dict) -> None:
        """Enqueue a hypothesis at the FRONT of the queue (priority escalation).

        Used by:
        - v104 escalation dispatcher (CONFIRMED → escalation hypotheses)
        - v104 SAST lead polling (SAST findings → priority hypotheses)
        """
        if not self._redis:
            return
        # Assign a prompt variant weighted by effectiveness
        import random
        variants = list(self._variant_weights.keys())
        weights = [self._variant_weights.get(v, 0.33) for v in variants]
        total = sum(weights)
        probs = [w / total for w in weights]
        variant = random.choices(variants, weights=probs, k=1)[0]
        hypothesis_dict["prompt_variant"] = variant
        hypothesis_dict["prompt_variant_instruction"] = self.PROMPT_VARIANTS.get(variant, "")

        data = json.dumps(hypothesis_dict, default=str)
        self._redis.lpush(self._queue_key, data)  # lpush = front of queue

    def record_variant_outcome(self, variant: str, confirmed: bool) -> None:
        """Track prompt variant effectiveness for DSPy-style optimization."""
        if not variant or not self._redis:
            return
        key = f"prompt_variant_stats:{self._run_id}:{variant}"
        if confirmed:
            self._redis.hincrby(key, "confirmed", 1)
        else:
            self._redis.hincrby(key, "total", 1)
        self._redis.expire(key, 86400)  # 24h TTL

    # =========================================================================
    # SAST-to-Hypothesis Bridge
    # =========================================================================

    def _ingest_sast_leads(
        self,
        technologies: List[str],
        target_url: str,
    ) -> List[Hypothesis]:
        """Read SAST leads from Redis and convert to testable hypotheses.

        SAST agents publish white-box findings (semgrep, bandit, trivy) to
        ``disc:{run_id}:sast_lead``. This method classifies each lead into
        the appropriate hunting mode and creates a Hypothesis for black-box
        runtime confirmation.
        """
        if not self._redis:
            return []

        stream_key = f"disc:{self._run_id}:sast_lead"
        try:
            entries = self._redis.xrange(stream_key, count=50)
        except Exception:
            return []

        if not entries:
            return []

        # Classify SAST vuln types into hunting modes
        _RCE_TYPES = {
            "deserialization", "eval", "ssti", "command_injection", "cmdi",
            "code_injection", "unsafe_exec", "pickle", "yaml_load",
            "file_upload", "ssrf_to_rce",
        }
        _SC_TYPES = {
            "cve", "dependency", "dependency_confusion", "typosquatting",
            "outdated_package", "vulnerable_dependency", "supply_chain",
        }

        hypotheses = []
        for _entry_id, fields in entries:
            # Redis returns bytes — decode
            data = {
                (k.decode() if isinstance(k, bytes) else k):
                (v.decode() if isinstance(v, bytes) else v)
                for k, v in fields.items()
            }

            vuln_type = data.get("vuln_type", "unknown").lower()
            endpoint = data.get("endpoint", data.get("source_file", ""))
            parameter = data.get("parameter", "")
            payload_hint = data.get("payload_hint", "")

            # Classify into hunting mode
            if vuln_type in _RCE_TYPES or any(t in vuln_type for t in ("serial", "inject", "exec")):
                mode = "zd_rce_hunter"
            elif vuln_type in _SC_TYPES or "cve" in vuln_type:
                mode = "zd_supply_chain_hunter"
            else:
                mode = "zd_chain_hunter"  # default fallback

            source_file = data.get("source_file", "")
            reasoning = (
                f"SAST agent found {vuln_type} in source code"
                + (f" at {source_file}" if source_file else "")
                + ". Needs black-box runtime confirmation."
            )
            test_procedure = (
                f"Test endpoint {endpoint} for {vuln_type}."
                f"{f' Parameter: {parameter}.' if parameter else ''}"
                f"{f' Payload hint: {payload_hint}.' if payload_hint else ''}"
                f" Confirm exploitability at runtime via browser/CLI."
            )

            hyp = Hypothesis(
                target_endpoint=endpoint,
                vuln_type=vuln_type,
                reasoning=reasoning,
                test_procedure=test_procedure,
                severity="critical" if mode == "zd_rce_hunter" else "high",
                from_pattern=True,
            )
            hyp.hunting_mode = mode
            hypotheses.append(hyp)

        return hypotheses

    @staticmethod
    def _detect_immunefi(target_url: str, technologies: List[str]) -> bool:
        """Detect if target is an Immunefi/DeFi program (browser-only constraint)."""
        url_lower = (target_url or "").lower()
        if any(sig in url_lower for sig in ("immunefi", ".eth", "defi", "dapp")):
            return True
        tech_lower = {t.lower() for t in technologies} if technologies else set()
        defi_signals = {"solidity", "hardhat", "foundry", "truffle", "openzeppelin", "vyper", "web3"}
        return bool(tech_lower & defi_signals)

    # =========================================================================
    # Formatting Helpers
    # =========================================================================

    def _format_attack_surface(self, surface, target_url: str) -> str:
        """Format attack surface data into a text summary for the LLM."""
        if not surface:
            return f"Target URL: {target_url}\n(No attack surface data available — generate hypotheses from URL patterns and known vulnerability classes.)"

        # Helper to get field from either dataclass or dict
        def _get(field, default=None):
            if default is None:
                default = []
            if isinstance(surface, dict):
                return surface.get(field, default)
            return getattr(surface, field, default) or default

        parts = []
        if target_url:
            parts.append(f"Target: {target_url}")

        # Endpoints
        endpoints = _get("endpoints")
        if endpoints:
            ep_lines = []
            for ep in endpoints[:50]:
                if hasattr(ep, "url"):
                    ep_lines.append(f"  {getattr(ep, 'method', 'GET')} {ep.url}")
                elif isinstance(ep, dict):
                    ep_lines.append(f"  {ep.get('method', 'GET')} {ep.get('url', ep.get('path', ''))}")
                elif isinstance(ep, str):
                    ep_lines.append(f"  {ep}")
            parts.append(f"Endpoints ({len(endpoints)} total, showing first 50):\n" + "\n".join(ep_lines))

        # Technologies
        techs = _get("technologies")
        if techs:
            parts.append(f"Technologies: {', '.join(str(t) for t in techs)}")

        # Auth flows
        auth = _get("auth_flows")
        if auth:
            parts.append(f"Auth flows: {json.dumps(auth, default=str)[:500]}")

        # Forms
        forms = _get("forms_with_params")
        if forms:
            form_lines = []
            for f in forms[:20]:
                if isinstance(f, dict):
                    form_lines.append(f"  {f.get('action', '')} params={f.get('params', [])}")
            if form_lines:
                parts.append(f"Forms:\n" + "\n".join(form_lines))

        # API routes
        api_routes = _get("api_routes")
        if api_routes:
            parts.append(f"API routes: {json.dumps(api_routes[:30], default=str)[:1000]}")

        return "\n\n".join(parts) if parts else f"Target: {target_url}"

    def _format_patterns(self, patterns: List[Any]) -> str:
        """Format cross-target patterns for injection into prompt."""
        if not patterns:
            return "No cross-target patterns available."
        try:
            from apps.zeroday_hunter.pattern_library import PatternLibrary
            # If patterns are ZeroDayPattern objects, use the library formatter
            if hasattr(patterns[0], "vuln_class"):
                return PatternLibrary._format_patterns_static(patterns)
        except Exception:
            pass
        # Fallback: format as simple list
        lines = []
        for i, p in enumerate(patterns[:10], 1):
            if isinstance(p, dict):
                lines.append(f"{i}. {p.get('vuln_class', 'unknown')} on {p.get('technology_match', 'unknown')}")
            else:
                lines.append(f"{i}. {p}")
        return "\n".join(lines) if lines else "No patterns."

    def _format_past_findings(self, past_findings: List[Dict[str, Any]]) -> str:
        """Format past findings for context (avoid FPs, regression test validated)."""
        if not past_findings:
            return ""
        lines = []
        validated = [f for f in past_findings if f.get("outcome") == "VALIDATED"]
        false_pos = [f for f in past_findings if f.get("outcome") == "FALSE_POSITIVE"]

        if validated:
            lines.append("REGRESSION TEST (these were VALIDATED before — retest them):")
            for f in validated[:5]:
                lines.append(f"  - {f.get('title', '')} [{f.get('severity', '')}] at {f.get('location', '')}")

        if false_pos:
            lines.append("\nAVOID (these were FALSE POSITIVE — don't waste time):")
            for f in false_pos[:5]:
                lines.append(f"  - {f.get('title', '')} at {f.get('location', '')}")

        return "\n".join(lines)


def _parse_json_response(response: str) -> Dict[str, Any]:
    """Extract JSON from LLM response (handles markdown code blocks)."""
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
    logger.warning("Failed to parse JSON from LLM response: %s...", text[:200])
    return {}
