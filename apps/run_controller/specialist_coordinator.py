"""SpecialistCoordinator — Tier 2 mid-level agent in the IBM hierarchical pattern.

Spawned by the RunController when a cluster of related vulnerability signals is
detected (e.g., 2+ auth issues in the same domain). Owns a single domain and runs
deep, domain-specific attack campaigns by spawning Tier 3 hypothesis workers.

Domains: injection, auth, api, supply_chain, infra.

Feature flag: SPECIALIST_COORDINATOR_ENABLED (default false).
Env: SPECIALIST_COORDINATOR_TIMEOUT_MIN (default 30).
"""
import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Signal categories — maps individual signal types to specialist domains
# ---------------------------------------------------------------------------

SIGNAL_CATEGORIES: Dict[str, List[str]] = {
    "injection": ["sqli", "xss", "ssti", "cmdi"],
    "auth": ["idor", "auth_bypass", "jwt", "oauth"],
    "api": ["bola", "mass_assignment", "graphql", "rate_limit_bypass"],
    "infra": ["ssrf", "misconfig", "cloud", "container_escape"],
    "supply_chain": ["dependency", "cve", "confusion", "typosquatting"],
}

# Reverse lookup: signal_type -> domain
_SIGNAL_TO_DOMAIN: Dict[str, str] = {}
for _domain, _types in SIGNAL_CATEGORIES.items():
    for _t in _types:
        _SIGNAL_TO_DOMAIN[_t] = _domain

# Minimum signal count to spawn a coordinator (supply_chain always spawns)
_MIN_SIGNALS_TO_SPAWN = 2

# ---------------------------------------------------------------------------
# Domain-specific methodology prompts
# ---------------------------------------------------------------------------

DOMAIN_METHODOLOGY_PROMPTS: Dict[str, str] = {
    "injection": (
        "You are an INJECTION specialist. Execute deep SQLi/XSS/SSTI extraction "
        "campaigns. Prioritize: (1) WAF bypass chains — encoding, case folding, "
        "nested payloads, comment injection. (2) Blind techniques — time-based, "
        "boolean-based, out-of-band. (3) Second-order injection via stored payloads. "
        "(4) Polyglot payloads that trigger multiple parser contexts. "
        "Always attempt data exfiltration proof-of-concept when injection confirmed."
    ),
    "auth": (
        "You are an AUTH specialist. Execute deep privilege escalation and account "
        "takeover campaigns. Prioritize: (1) Vertical privilege escalation — IDOR "
        "on admin endpoints, role parameter tampering. (2) OAuth flow abuse — "
        "redirect_uri manipulation, PKCE downgrade, token leakage. (3) JWT attacks "
        "— alg:none, key confusion (RS256→HS256), JKU/X5U injection, claim tampering. "
        "(4) Session fixation, cookie scope issues, concurrent login abuse."
    ),
    "api": (
        "You are an API specialist. Execute deep API abuse campaigns. Prioritize: "
        "(1) BOLA/IDOR — enumerate object IDs, UUID prediction, sequential access. "
        "(2) Mass assignment — hidden writable fields, role/isAdmin injection via "
        "PUT/PATCH. (3) Rate limit bypass — header rotation (X-Forwarded-For, "
        "X-Real-IP), endpoint case variation, HTTP method override. (4) GraphQL "
        "depth/complexity attacks — nested queries, batched mutations, introspection "
        "data extraction."
    ),
    "supply_chain": (
        "You are a SUPPLY CHAIN specialist. Execute dependency analysis and known "
        "vulnerability matching. Prioritize: (1) Dependency confusion — check for "
        "internal package names on public registries. (2) Transitive CVE matching — "
        "deep dependency tree analysis against NVD/OSV. (3) Typosquatting detection "
        "on npm/PyPI/Maven. (4) Outdated framework fingerprinting with exploit "
        "chain construction. Always run regardless of signal count."
    ),
    "infra": (
        "You are an INFRA specialist. Execute cloud metadata and internal scanning "
        "campaigns. Prioritize: (1) SSRF → cloud metadata — AWS IMDSv1/v2, GCP, "
        "Azure metadata endpoints via redirect chains. (2) Internal port scanning "
        "via SSRF pivot. (3) Container escape techniques — mounted sockets, "
        "CAP_SYS_ADMIN, procfs writes. (4) Misconfigured cloud storage — S3 bucket "
        "policies, GCS ACLs, Azure blob anonymous access."
    ),
}

# ---------------------------------------------------------------------------
# Escalation hypothesis templates (domain-specific deep-dive hypotheses)
# ---------------------------------------------------------------------------

ESCALATION_TEMPLATES: Dict[str, List[Dict[str, Any]]] = {
    "injection": [
        {"id": "sqli_blind_time", "title": "Time-based blind SQLi extraction", "severity": "critical",
         "test_plan": "Inject SLEEP/WAITFOR payloads into confirmed injectable params, extract DB version via binary search"},
        {"id": "sqli_waf_bypass", "title": "WAF bypass via encoding chains", "severity": "high",
         "test_plan": "Apply double URL-encode, unicode normalization, comment injection to bypass WAF on confirmed SQLi"},
        {"id": "xss_csp_bypass", "title": "CSP bypass via XSS", "severity": "high",
         "test_plan": "Identify CSP whitelisted domains with JSONP/Angular endpoints for script gadget injection"},
        {"id": "ssti_rce", "title": "SSTI to RCE escalation", "severity": "critical",
         "test_plan": "Identify template engine, construct MRO chain for command execution"},
        {"id": "second_order_sqli", "title": "Second-order SQL injection", "severity": "high",
         "test_plan": "Store payload in profile/comment fields, trigger via admin/export/search features"},
    ],
    "auth": [
        {"id": "vertical_privesc", "title": "Vertical privilege escalation", "severity": "critical",
         "test_plan": "Replay admin-only API calls with low-priv session token, check for IDOR on admin objects"},
        {"id": "oauth_redirect", "title": "OAuth redirect_uri manipulation", "severity": "high",
         "test_plan": "Test open redirect in redirect_uri param, subdomain takeover, path traversal in callback"},
        {"id": "jwt_alg_none", "title": "JWT algorithm confusion", "severity": "critical",
         "test_plan": "Send alg:none token, test RS256→HS256 confusion with public key as HMAC secret"},
        {"id": "account_takeover", "title": "Account takeover via password reset", "severity": "critical",
         "test_plan": "Test reset token predictability, host header injection, email parameter pollution"},
        {"id": "session_fixation", "title": "Session fixation attack", "severity": "high",
         "test_plan": "Verify session ID regeneration on login, test cookie domain scope, SameSite bypass"},
    ],
    "api": [
        {"id": "bola_enum", "title": "BOLA object enumeration", "severity": "high",
         "test_plan": "Enumerate sequential/predictable IDs on all resource endpoints, cross-tenant access"},
        {"id": "mass_assign", "title": "Mass assignment escalation", "severity": "critical",
         "test_plan": "Send extra fields (role, isAdmin, verified) in PUT/PATCH, check for state mutation"},
        {"id": "graphql_depth", "title": "GraphQL depth/complexity attack", "severity": "medium",
         "test_plan": "Construct deeply nested queries, test query batching, extract full schema via introspection"},
        {"id": "rate_limit_bypass", "title": "Rate limit bypass", "severity": "medium",
         "test_plan": "Rotate X-Forwarded-For, vary case/encoding, use HTTP method override to bypass limits"},
        {"id": "api_versioning", "title": "Deprecated API version exploitation", "severity": "high",
         "test_plan": "Probe /v1/, /api/v0/, legacy endpoints for missing auth or weakened validation"},
    ],
    "supply_chain": [
        {"id": "dep_confusion", "title": "Dependency confusion attack", "severity": "critical",
         "test_plan": "Check internal package names against public npm/PyPI/Maven registries"},
        {"id": "transitive_cve", "title": "Transitive dependency CVE", "severity": "high",
         "test_plan": "Deep dependency tree scan, match against NVD for exploitable CVEs in transitive deps"},
        {"id": "typosquat", "title": "Typosquatting detection", "severity": "medium",
         "test_plan": "Generate typosquat variants of declared dependencies, check for malicious packages"},
        {"id": "outdated_framework", "title": "Outdated framework with known exploits", "severity": "high",
         "test_plan": "Fingerprint framework version, match CVEs, construct exploit chain"},
        {"id": "lockfile_integrity", "title": "Lockfile integrity verification", "severity": "medium",
         "test_plan": "Verify lockfile checksums match declared sources, detect lockfile injection"},
    ],
    "infra": [
        {"id": "ssrf_cloud_meta", "title": "SSRF to cloud metadata extraction", "severity": "critical",
         "test_plan": "Chain SSRF through redirect to IMDSv1/v2, extract IAM credentials"},
        {"id": "internal_scan", "title": "Internal network scanning via SSRF", "severity": "high",
         "test_plan": "Use confirmed SSRF to enumerate internal services on 10.x/172.x/192.168.x ranges"},
        {"id": "container_escape", "title": "Container escape techniques", "severity": "critical",
         "test_plan": "Probe for Docker socket, SYS_ADMIN cap, writable cgroups, procfs self/exe"},
        {"id": "s3_misconfig", "title": "Cloud storage misconfiguration", "severity": "high",
         "test_plan": "Enumerate S3/GCS/Azure buckets from JS/config, test anonymous read/write/list"},
        {"id": "exposed_services", "title": "Exposed internal services", "severity": "medium",
         "test_plan": "Probe common internal ports (6379, 9200, 27017, 5432) via SSRF or direct access"},
    ],
}


# ---------------------------------------------------------------------------
# Signal clustering — determines whether to spawn a coordinator
# ---------------------------------------------------------------------------

def should_spawn_coordinator(signals: List[Dict[str, Any]]) -> Optional[str]:
    """Determine if a specialist coordinator should be spawned.

    Examines a list of signal dicts (each having at minimum a 'type' key)
    and returns the domain name if 2+ related signals are found.

    supply_chain domain is always spawned (1 signal is enough) since it
    should run on every engagement.

    Returns:
        Domain name (str) if a coordinator should be spawned, else None.
    """
    domain_counts: Dict[str, int] = {}
    for sig in signals:
        sig_type = sig.get("type", "").lower()
        domain = _SIGNAL_TO_DOMAIN.get(sig_type)
        if domain:
            domain_counts[domain] = domain_counts.get(domain, 0) + 1

    # supply_chain always spawns (per spec)
    if domain_counts.get("supply_chain", 0) >= 1:
        return "supply_chain"

    # Other domains need 2+ related signals
    for domain, count in domain_counts.items():
        if count >= _MIN_SIGNALS_TO_SPAWN:
            return domain

    return None


def cluster_signals_by_domain(signals: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Group signals by specialist domain.

    Returns dict of domain -> [signals] for all domains that meet the
    spawn threshold (2+ signals, or 1+ for supply_chain).
    """
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for sig in signals:
        sig_type = sig.get("type", "").lower()
        domain = _SIGNAL_TO_DOMAIN.get(sig_type)
        if domain:
            grouped.setdefault(domain, []).append(sig)

    # Filter to domains meeting spawn threshold
    result: Dict[str, List[Dict[str, Any]]] = {}
    for domain, domain_signals in grouped.items():
        if domain == "supply_chain" or len(domain_signals) >= _MIN_SIGNALS_TO_SPAWN:
            result[domain] = domain_signals

    return result


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class CoordinatorHypothesis:
    """A domain-specific hypothesis generated by the coordinator."""
    id: str
    title: str
    severity: str
    test_plan: str
    domain: str
    source_signals: List[str] = field(default_factory=list)
    status: str = "pending"  # pending | dispatched | completed | failed
    verdict: Optional[Dict[str, Any]] = None
    worker_id: Optional[str] = None


@dataclass
class CoordinatorResult:
    """Summary result from a specialist coordinator run."""
    domain: str
    run_id: str
    hypotheses_total: int = 0
    hypotheses_tested: int = 0
    findings_confirmed: int = 0
    findings_false_positive: int = 0
    elapsed_sec: float = 0.0
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# SpecialistCoordinator
# ---------------------------------------------------------------------------

class SpecialistCoordinator:
    """Tier 2 specialist coordinator — owns a single vulnerability domain.

    Spawned as a K8s Job by the RunController when signal clustering detects
    2+ related vulnerability signals. Generates domain-specific hypotheses
    and spawns Tier 3 hypothesis workers to test them.

    Lifecycle:
        1. Load signals + scope from Redis/env
        2. Generate deep hypotheses from escalation templates + signals
        3. Spawn workers (reuses launch_subspecialist_pod)
        4. Poll worker verdicts, spawn replacements
        5. Publish consolidated findings to Redis
        6. Exit when timeout or all hypotheses tested
    """

    # Max concurrent workers per coordinator
    MAX_CONCURRENT_WORKERS = 5

    # Worker timeout (minutes) — individual hypothesis test
    WORKER_TIMEOUT_MIN = 10

    def __init__(
        self,
        run_id: str,
        domain: str,
        signals: List[Dict[str, Any]],
        timeout_min: int = 30,
    ):
        if domain not in DOMAIN_METHODOLOGY_PROMPTS:
            raise ValueError(f"Unknown specialist domain: {domain}")

        self.run_id = run_id
        self.domain = domain
        self.signals = signals
        self.timeout_min = timeout_min

        self._namespace = os.getenv("AGENT_NAMESPACE", "vext-runs")
        self._agent_image = os.getenv("AGENT_IMAGE", "")
        self._redis_client = None
        self._shutdown_requested = False
        self._hypotheses: List[CoordinatorHypothesis] = []
        self._active_workers: Dict[str, CoordinatorHypothesis] = {}  # worker_id -> hypothesis
        self._result = CoordinatorResult(domain=domain, run_id=run_id)

    def request_shutdown(self):
        """Called from SIGTERM handler."""
        self._shutdown_requested = True

    # =========================================================================
    # REDIS
    # =========================================================================

    def _get_redis(self):
        """Get or create a Redis client."""
        if self._redis_client is not None:
            return self._redis_client
        redis_url = os.getenv("REDIS_URL", os.getenv("REDIS_RATE_LIMIT_URL", ""))
        if redis_url:
            try:
                import redis
                self._redis_client = redis.Redis.from_url(redis_url, decode_responses=False)
                self._redis_client.ping()
                return self._redis_client
            except Exception as e:
                logger.warning("[%s][%s] Could not connect to Redis: %s",
                               self.run_id[:8], self.domain, e)
        return None

    # =========================================================================
    # HYPOTHESIS GENERATION
    # =========================================================================

    def _generate_hypotheses(self) -> List[CoordinatorHypothesis]:
        """Generate domain-specific hypotheses from escalation templates and signals.

        Combines static escalation templates with signal-informed targeting:
        each template is enriched with the actual endpoints/params from signals.
        """
        templates = ESCALATION_TEMPLATES.get(self.domain, [])
        hypotheses: List[CoordinatorHypothesis] = []

        # Extract target info from signals for contextualization
        signal_endpoints = []
        signal_params = []
        for sig in self.signals:
            if sig.get("endpoint"):
                signal_endpoints.append(sig["endpoint"])
            if sig.get("parameter"):
                signal_params.append(sig["parameter"])

        for tpl in templates:
            hyp_id = f"coord-{self.domain}-{tpl['id']}-{uuid4().hex[:6]}"

            # Enrich test plan with signal context
            enriched_plan = tpl["test_plan"]
            if signal_endpoints:
                enriched_plan += f"\nTarget endpoints from signals: {', '.join(signal_endpoints[:5])}"
            if signal_params:
                enriched_plan += f"\nSuspect parameters: {', '.join(signal_params[:5])}"

            hyp = CoordinatorHypothesis(
                id=hyp_id,
                title=tpl["title"],
                severity=tpl["severity"],
                test_plan=enriched_plan,
                domain=self.domain,
                source_signals=[s.get("type", "unknown") for s in self.signals],
            )
            hypotheses.append(hyp)

        # Prioritize: critical > high > medium > low
        severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        hypotheses.sort(key=lambda h: severity_order.get(h.severity, 4))

        logger.info(
            "[%s][%s] Generated %d hypotheses from %d signals",
            self.run_id[:8], self.domain, len(hypotheses), len(self.signals),
        )
        return hypotheses

    # =========================================================================
    # WORKER MANAGEMENT
    # =========================================================================

    def _build_worker_env(self) -> Dict[str, str]:
        """Build environment variables for hypothesis worker pods."""
        env: Dict[str, str] = {
            "RUN_ID": self.run_id,
            "CONTROL_PLANE_INTERNAL_URL": os.getenv(
                "CONTROL_PLANE_INTERNAL_URL",
                "http://vext-api.vext.svc.cluster.local:8000",
            ),
            "CONTROL_PLANE_API_URL": os.getenv(
                "CONTROL_PLANE_INTERNAL_URL",
                "http://vext-api.vext.svc.cluster.local:8000",
            ),
            "INTERNAL_SERVICE_TOKEN": os.getenv("INTERNAL_SERVICE_TOKEN", ""),
            "REDIS_URL": os.getenv("REDIS_URL", ""),
            "PYTHONUNBUFFERED": "1",
            "VEXT_LLM_PROVIDER": os.getenv("VEXT_LLM_PROVIDER", "alloy"),
        }

        # Inherit LLM/Bedrock config
        for key in ("BEDROCK_ALLOY_MODELS", "BEDROCK_ALLOY_WEIGHTS",
                     "AWS_DEFAULT_REGION", "AWS_REGION"):
            val = os.getenv(key)
            if val:
                env[key] = val

        return env

    def _spawn_worker(self, hypothesis: CoordinatorHypothesis) -> Optional[str]:
        """Spawn a Tier 3 hypothesis worker pod for a single hypothesis.

        Returns worker_id on success, None on failure.
        """
        from apps.agentic_orchestrator.k8s_jobs import launch_subspecialist_pod

        worker_id = f"spec-{self.domain[:4]}-{hypothesis.id[-6:]}-{uuid4().hex[:4]}"
        worker_env = self._build_worker_env()

        context = {
            "hypothesis_id": hypothesis.id,
            "title": hypothesis.title,
            "severity": hypothesis.severity,
            "test_plan": hypothesis.test_plan,
            "domain": self.domain,
            "methodology": DOMAIN_METHODOLOGY_PROMPTS[self.domain],
            "source_signals": hypothesis.source_signals,
        }

        try:
            job_name = launch_subspecialist_pod(
                run_id=self.run_id,
                sub_agent_id=worker_id,
                namespace=self._namespace,
                image=self._agent_image,
                subspecialty=f"specialist_{self.domain}",
                context=context,
                parent_env=worker_env,
                parent_agent_id=f"coordinator-{self.domain}",
                timeout_minutes=self.WORKER_TIMEOUT_MIN,
                resource_tier="light",
            )
            logger.info(
                "[%s][%s] Spawned worker %s for hypothesis %s → job %s",
                self.run_id[:8], self.domain, worker_id, hypothesis.title, job_name,
            )
            hypothesis.status = "dispatched"
            hypothesis.worker_id = worker_id
            return worker_id
        except Exception as e:
            logger.error(
                "[%s][%s] Failed to spawn worker for %s: %s",
                self.run_id[:8], self.domain, hypothesis.title, e,
            )
            hypothesis.status = "failed"
            return None

    def _read_worker_verdict(self, r, worker_id: str) -> Optional[Dict[str, Any]]:
        """Read verdict from worker's Redis Stream (non-blocking)."""
        if not r:
            return None
        stream_key = f"hyp_result:{self.run_id}:{worker_id}"
        try:
            entries = r.xrange(stream_key, count=1)
            if entries:
                _entry_id, fields = entries[0]
                raw = fields.get(b"data") or fields.get("data", b"{}")
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8")
                return json.loads(raw)
        except Exception:
            pass
        return None

    # =========================================================================
    # RESULT REPORTING
    # =========================================================================

    def _publish_result(self, r) -> None:
        """Publish coordinator summary to Redis for the RunController to consume."""
        if not r:
            return

        result_key = f"specialist_result:{self.run_id}:{self.domain}"
        result_data = {
            "domain": self._result.domain,
            "run_id": self._result.run_id,
            "hypotheses_total": self._result.hypotheses_total,
            "hypotheses_tested": self._result.hypotheses_tested,
            "findings_confirmed": self._result.findings_confirmed,
            "findings_false_positive": self._result.findings_false_positive,
            "elapsed_sec": self._result.elapsed_sec,
            "error": self._result.error,
        }

        try:
            r.xadd(
                result_key,
                {"data": json.dumps(result_data, default=str)},
                maxlen=10,
            )
            logger.info(
                "[%s][%s] Published coordinator result: %d tested, %d confirmed",
                self.run_id[:8], self.domain,
                self._result.hypotheses_tested, self._result.findings_confirmed,
            )
        except Exception as e:
            logger.error("[%s][%s] Failed to publish result: %s",
                         self.run_id[:8], self.domain, e)

    def _publish_finding(self, r, hypothesis: CoordinatorHypothesis, verdict: Dict[str, Any]) -> None:
        """Publish a confirmed finding to the run's findings stream."""
        if not r:
            return

        finding_data = {
            "source": f"specialist_coordinator:{self.domain}",
            "hypothesis_id": hypothesis.id,
            "title": hypothesis.title,
            "severity": hypothesis.severity,
            "domain": self.domain,
            "test_plan": hypothesis.test_plan,
            "verdict": verdict,
        }

        try:
            stream_key = f"specialist_findings:{self.run_id}"
            r.xadd(
                stream_key,
                {"data": json.dumps(finding_data, default=str)},
                maxlen=500,
            )
        except Exception as e:
            logger.warning("[%s][%s] Failed to publish finding: %s",
                           self.run_id[:8], self.domain, e)

    # =========================================================================
    # MAIN LOOP
    # =========================================================================

    async def run(self) -> CoordinatorResult:
        """Main coordinator loop.

        1. Generate hypotheses
        2. Spawn workers up to MAX_CONCURRENT_WORKERS
        3. Poll for verdicts, spawn replacements
        4. Repeat until all tested or timeout
        5. Publish consolidated result
        """
        start_time = time.time()
        deadline = start_time + (self.timeout_min * 60)

        r = self._get_redis()

        # 1. Generate hypotheses
        self._hypotheses = self._generate_hypotheses()
        self._result.hypotheses_total = len(self._hypotheses)

        if not self._hypotheses:
            logger.warning("[%s][%s] No hypotheses generated, exiting",
                           self.run_id[:8], self.domain)
            self._result.elapsed_sec = time.time() - start_time
            self._publish_result(r)
            return self._result

        pending_queue = list(self._hypotheses)  # shallow copy, ordered by priority

        logger.info(
            "[%s][%s] Starting coordinator loop: %d hypotheses, %d min timeout",
            self.run_id[:8], self.domain, len(pending_queue), self.timeout_min,
        )

        # 2. Main loop
        while not self._shutdown_requested and time.time() < deadline:
            # 2a. Spawn workers up to concurrency limit
            while (
                pending_queue
                and len(self._active_workers) < self.MAX_CONCURRENT_WORKERS
                and not self._shutdown_requested
            ):
                hyp = pending_queue.pop(0)
                worker_id = self._spawn_worker(hyp)
                if worker_id:
                    self._active_workers[worker_id] = hyp

            # 2b. Poll for completed workers
            for worker_id in list(self._active_workers.keys()):
                verdict = self._read_worker_verdict(r, worker_id)
                if verdict:
                    hyp = self._active_workers.pop(worker_id)
                    hyp.status = "completed"
                    hyp.verdict = verdict
                    self._result.hypotheses_tested += 1

                    confirmed = verdict.get("confirmed", False)
                    if confirmed:
                        self._result.findings_confirmed += 1
                        self._publish_finding(r, hyp, verdict)
                        logger.info(
                            "[%s][%s] CONFIRMED: %s (severity=%s)",
                            self.run_id[:8], self.domain, hyp.title, hyp.severity,
                        )
                    else:
                        self._result.findings_false_positive += 1
                        logger.debug(
                            "[%s][%s] Not confirmed: %s",
                            self.run_id[:8], self.domain, hyp.title,
                        )

            # 2c. Check if all done
            if not pending_queue and not self._active_workers:
                logger.info("[%s][%s] All hypotheses tested", self.run_id[:8], self.domain)
                break

            # 2d. Brief sleep to avoid tight polling
            await asyncio.sleep(5)

        # 3. Drain remaining workers (grace period)
        if self._active_workers:
            grace_deadline = time.time() + 60
            logger.info(
                "[%s][%s] Draining %d active workers (60s grace)",
                self.run_id[:8], self.domain, len(self._active_workers),
            )
            while self._active_workers and time.time() < grace_deadline:
                for worker_id in list(self._active_workers.keys()):
                    verdict = self._read_worker_verdict(r, worker_id)
                    if verdict:
                        hyp = self._active_workers.pop(worker_id)
                        hyp.status = "completed"
                        hyp.verdict = verdict
                        self._result.hypotheses_tested += 1
                        if verdict.get("confirmed", False):
                            self._result.findings_confirmed += 1
                            self._publish_finding(r, hyp, verdict)
                        else:
                            self._result.findings_false_positive += 1
                await asyncio.sleep(3)

        # 4. Publish summary
        self._result.elapsed_sec = time.time() - start_time

        if self._shutdown_requested:
            self._result.error = "shutdown_requested"
        elif time.time() >= deadline:
            self._result.error = "timeout"

        self._publish_result(r)

        logger.info(
            "[%s][%s] Coordinator finished: %d/%d tested, %d confirmed, %.1fs elapsed",
            self.run_id[:8], self.domain,
            self._result.hypotheses_tested, self._result.hypotheses_total,
            self._result.findings_confirmed, self._result.elapsed_sec,
        )

        return self._result

    # =========================================================================
    # CLEANUP
    # =========================================================================

    def cleanup(self) -> None:
        """Clean up resources on exit."""
        if self._redis_client:
            try:
                self._redis_client.close()
            except Exception:
                pass
            self._redis_client = None
