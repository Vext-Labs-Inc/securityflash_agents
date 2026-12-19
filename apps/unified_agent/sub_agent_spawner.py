"""
SubAgentSpawner v100 — Parent agents dynamically spawn focused child agents.

When a parent agent identifies a high-confidence vulnerability signal that
warrants deeper investigation, it calls spawn_specialist() to create a
dedicated child agent pod with full context inheritance.

Children:
  - Inherit parent's target fingerprint, discoveries, and technique graph
  - Focus on ONE specific task (no discovery queue consumption)
  - Report findings back to parent via Redis (sub_agent_results:{run_id}:{parent_id})
  - Auto-terminate after max_iterations or timeout
  - Cannot recursively spawn their own children (single depth)

Max children per parent: configurable, default 5.
K8s Jobs are created using the same pattern as launch_agent_pod() in k8s_jobs.py.

Redis keys used:
  sub_agent_results:{run_id}:{parent_id}  — Stream of child results
  sub_agent_active:{run_id}:{parent_id}   — Hash of active child IDs
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)

_MAX_CHILDREN_DEFAULT = int(os.getenv("SUB_AGENT_MAX_CHILDREN", "5"))
_CHILD_TIMEOUT_S       = int(os.getenv("SUB_AGENT_TIMEOUT_S",   "600"))  # 10 min
_CHILD_MAX_ITER        = int(os.getenv("SUB_AGENT_MAX_ITER",    "100"))
_RESULT_WAIT_S         = int(os.getenv("SUB_AGENT_RESULT_WAIT_S", "300"))
_REDIS_TTL_S           = 7200  # 2 hours
_REDIS_POOL            = None  # module-level ConnectionPool singleton


# ---------------------------------------------------------------------------
# Specialty definitions
# ---------------------------------------------------------------------------

SPECIALTIES: Dict[str, Dict[str, Any]] = {
    "sqli_deep": {
        "description": "Dedicated SQLi exploitation on a specific parameter",
        "tools":       ["inject.sqlmap", "inject.commix", "inject.nosqlmap"],
        "chain":       "exploit",
        "objective":   "Achieve SQL injection on target param, extract schema, dump credentials",
    },
    "auth_bypass": {
        "description": "Focused authentication testing",
        "tools":       ["auth.hydra", "auth.jwt_tool", "auth.oauth_tester"],
        "chain":       "auth",
        "objective":   "Bypass authentication mechanisms and achieve privilege escalation",
    },
    "ssrf_chain": {
        "description": "SSRF discovery and full exploitation chain",
        "tools":       ["scan.nuclei", "util.ssrf_probe"],
        "chain":       "ssrf",
        "objective":   "Reach internal services or IMDS via SSRF, extract credentials",
    },
    "xss_hunter": {
        "description": "Dedicated XSS hunting across all endpoints",
        "tools":       ["xss.dalfox", "xss.crlfuzz"],
        "chain":       "xss",
        "objective":   "Find and confirm XSS vulnerabilities with full PoC",
    },
    "privesc": {
        "description": "Privilege escalation from current access level",
        "tools":       ["sast.semgrep", "inject.sqlmap"],
        "chain":       "auth",
        "objective":   "Escalate from authenticated user to admin/superuser",
    },
    "data_exfil": {
        "description": "Extract maximum data from confirmed vulnerability",
        "tools":       ["inject.sqlmap"],
        "chain":       "exploit",
        "objective":   "Dump database contents, extract PII, credentials, secrets",
    },
    "waf_bypass": {
        "description": "Dedicated WAF evasion for a specific payload type",
        "tools":       ["util.payload_mutate"],
        "chain":       "bypass",
        "objective":   "Find WAF bypass combination and deliver blocked payload",
    },
    "api_fuzzer": {
        "description": "Deep API endpoint fuzzing",
        "tools":       ["enum.kiterunner", "enum.arjun", "scan.nuclei"],
        "chain":       "enum",
        "objective":   "Discover hidden endpoints, fuzz parameters, find broken auth",
    },
    "source_review": {
        "description": "SAST analysis of discovered source code",
        "tools":       ["sast.semgrep", "sast.bandit", "sast.trivy"],
        "chain":       None,
        "objective":   "Identify vulnerabilities in exposed source code or configurations",
    },
}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SpawnRequest:
    specialty: str
    target: str
    param: Optional[str] = None
    context: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    parent_finding: Optional[str] = None
    priority: int = 5  # 1 = highest


@dataclass
class SubAgentResult:
    child_id: str
    specialty: str
    target: str
    completed: bool
    findings: List[Dict[str, Any]] = field(default_factory=list)
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    technique_ids: List[str] = field(default_factory=list)
    duration_s: float = 0.0
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# SubAgentSpawner
# ---------------------------------------------------------------------------

class SubAgentSpawner:
    """
    Manages the lifecycle of specialist child agent pods.

    Call `spawn_specialist()` when parent confidence > 0.7 that a vuln exists
    but deeper exploitation is needed.  Call `collect_results()` to wait for
    children to complete and harvest their findings.
    """

    def __init__(
        self,
        run_id: str,
        parent_id: str,
        agent_image: str = "",
        runs_namespace: str = "vext-runs",
        redis_url: str = "",
        api_base_url: str = "",
        internal_token: str = "",
        max_children: int = _MAX_CHILDREN_DEFAULT,
    ):
        self.run_id = run_id
        self.parent_id = parent_id
        self._agent_image = agent_image or os.getenv("AGENT_IMAGE", "")
        self._namespace = runs_namespace
        self._redis_url = redis_url or os.getenv("REDIS_URL", "")
        self._api_base = api_base_url or os.getenv(
            "CONTROL_PLANE_INTERNAL_URL",
            "http://vext-api.vext.svc.cluster.local:8000",
        )
        self._token = internal_token or os.getenv("INTERNAL_SERVICE_TOKEN", "")
        self._max_children = max_children
        self._active_children: Dict[str, str] = {}  # child_id → specialty
        self._redis = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def spawn_specialist(self, request: SpawnRequest) -> Optional[str]:
        """
        Spawn a specialist child agent pod.

        Returns the child_id if spawned successfully, None if spawn was blocked
        (e.g., max children reached, unknown specialty).
        """
        if request.specialty not in SPECIALTIES:
            logger.warning("[spawner] unknown specialty %r", request.specialty)
            return None

        if len(self._active_children) >= self._max_children:
            logger.info(
                "[spawner] max children (%d) reached — rejecting %s",
                self._max_children, request.specialty,
            )
            return None

        child_id = f"child-{uuid4().hex[:8]}"
        spec = SPECIALTIES[request.specialty]

        env_vars = self._build_child_env(child_id, request, spec)

        try:
            await self._launch_k8s_job(child_id, env_vars)
            self._active_children[child_id] = request.specialty
            await self._register_child(child_id, request.specialty, request.target)

            logger.info(
                "[spawner] spawned child %s specialty=%s target=%s confidence=%.2f",
                child_id, request.specialty, request.target, request.confidence,
            )
            return child_id
        except Exception as exc:
            logger.error("[spawner] failed to spawn %s: %s", request.specialty, exc, exc_info=True)
            return None

    async def collect_results(
        self,
        child_ids: Optional[List[str]] = None,
        timeout_s: float = _RESULT_WAIT_S,
    ) -> List[SubAgentResult]:
        """
        Wait for child agents to report results via Redis stream.
        Returns collected SubAgentResult objects.
        """
        targets = child_ids or list(self._active_children.keys())
        results: List[SubAgentResult] = []
        stream_key = f"sub_agent_results:{self.run_id}:{self.parent_id}"

        t0 = time.monotonic()
        pending = set(targets)

        r = self._get_redis()
        if r is None:
            logger.warning("[spawner] Redis unavailable — cannot collect child results")
            return []

        while pending and (time.monotonic() - t0) < timeout_s:
            try:
                messages = r.xread({stream_key: "0-0"}, count=20, block=2000)
                if messages:
                    for _stream, entries in messages:
                        for _msg_id, data in entries:
                            child_id = data.get("child_id", "")
                            if child_id in pending:
                                result = self._parse_result(data)
                                results.append(result)
                                pending.discard(child_id)
                                self._active_children.pop(child_id, None)
                                logger.info(
                                    "[spawner] child %s completed findings=%d",
                                    child_id, len(result.findings),
                                )
            except Exception as exc:
                logger.debug("[spawner] result collection error: %s", exc)
                await asyncio.sleep(2)

        if pending:
            logger.info(
                "[spawner] %d children did not respond within timeout: %s",
                len(pending), list(pending),
            )

        return results

    def active_count(self) -> int:
        return len(self._active_children)

    def can_spawn(self) -> bool:
        return len(self._active_children) < self._max_children

    async def publish_result(self, child_id: str, result: SubAgentResult) -> None:
        """Called by child agents to publish their result to the parent's stream."""
        stream_key = f"sub_agent_results:{self.run_id}:{self.parent_id}"
        r = self._get_redis()
        if r is None:
            return
        try:
            payload = {
                "child_id":   child_id,
                "specialty":  result.specialty,
                "target":     result.target,
                "completed":  "1" if result.completed else "0",
                "findings":   json.dumps(result.findings),
                "evidence":   json.dumps(result.evidence),
                "duration_s": str(result.duration_s),
                "error":      result.error or "",
            }
            r.xadd(stream_key, payload)
            r.expire(stream_key, _REDIS_TTL_S)
        except Exception as exc:
            logger.warning("[spawner] failed to publish result: %s", exc)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_child_env(
        self,
        child_id: str,
        request: SpawnRequest,
        spec: Dict[str, Any],
    ) -> Dict[str, str]:
        """Build environment variables to inject into the child pod."""
        return {
            "RUN_ID":                    self.run_id,
            "AGENT_ID":                  child_id,
            "PARENT_AGENT_ID":           self.parent_id,
            "SUB_AGENT_SPECIALTY":       request.specialty,
            "SUB_AGENT_TARGET":          request.target,
            "SUB_AGENT_PARAM":           request.param or "",
            "SUB_AGENT_OBJECTIVE":       spec["objective"],
            "SUB_AGENT_TOOLS":           ",".join(spec["tools"]),
            "SUB_AGENT_CHAIN":           spec.get("chain") or "",
            "SUB_AGENT_CONTEXT":         json.dumps(request.context)[:4096],
            "SUB_AGENT_MAX_ITERATIONS":  str(_CHILD_MAX_ITER),
            "SUB_AGENT_TIMEOUT_S":       str(_CHILD_TIMEOUT_S),
            "AGENT_MODE":                "sub_agent",
            "REDIS_URL":                 self._redis_url,
            "CONTROL_PLANE_INTERNAL_URL": self._api_base,
            "INTERNAL_SERVICE_TOKEN":    self._token,
            # Prevent recursive spawning
            "SUB_AGENT_SPAWN_DISABLED":  "true",
        }

    async def _launch_k8s_job(self, child_id: str, env_vars: Dict[str, str]) -> None:
        """Launch a Kubernetes Job for the child agent."""
        try:
            from kubernetes import client as k8s_client, config as k8s_config
            try:
                k8s_config.load_incluster_config()
            except Exception:
                k8s_config.load_kube_config()

            batch_v1 = k8s_client.BatchV1Api()
            job_name = f"vext-sub-{self.run_id[:8]}-{child_id}"

            env_list = [
                k8s_client.V1EnvVar(name=k, value=v)
                for k, v in env_vars.items()
            ]

            container = k8s_client.V1Container(
                name="sub-agent",
                image=self._agent_image,
                env=env_list,
                image_pull_policy="IfNotPresent",
                command=["python", "-m", "apps.unified_agent.sub_agent_entrypoint"],
                resources=k8s_client.V1ResourceRequirements(
                    requests={"cpu": "250m", "memory": "512Mi"},
                    limits={"cpu": "1",    "memory": "2Gi"},
                ),
            )

            job = k8s_client.V1Job(
                api_version="batch/v1",
                kind="Job",
                metadata=k8s_client.V1ObjectMeta(
                    name=job_name,
                    namespace=self._namespace,
                    labels={
                        "vext/runId":    self.run_id,
                        "vext/parentId": self.parent_id,
                        "vext/type":     "sub-agent",
                    },
                ),
                spec=k8s_client.V1JobSpec(
                    ttl_seconds_after_finished=300,
                    active_deadline_seconds=_CHILD_TIMEOUT_S + 60,
                    template=k8s_client.V1PodTemplateSpec(
                        metadata=k8s_client.V1ObjectMeta(
                            labels={
                                "vext/runId":    self.run_id,
                                "vext/parentId": self.parent_id,
                                "app":           "vext-sub-agent",
                            }
                        ),
                        spec=k8s_client.V1PodSpec(
                            restart_policy="Never",
                            containers=[container],
                            service_account_name="vext-agent",
                        ),
                    ),
                    backoff_limit=0,
                ),
            )

            batch_v1.create_namespaced_job(namespace=self._namespace, body=job)
            logger.info("[spawner] K8s Job created: %s", job_name)

        except ImportError:
            # kubernetes SDK not available (e.g., during local testing)
            logger.warning("[spawner] kubernetes SDK not available — skipping K8s job launch")
            raise
        except Exception as exc:
            logger.error("[spawner] K8s job creation failed: %s", exc)
            raise

    async def _register_child(
        self,
        child_id: str,
        specialty: str,
        target: str,
    ) -> None:
        """Register active child in Redis for visibility."""
        r = self._get_redis()
        if r is None:
            return
        try:
            hash_key = f"sub_agent_active:{self.run_id}:{self.parent_id}"
            r.hset(hash_key, child_id, json.dumps({
                "specialty": specialty,
                "target": target,
                "spawned_at": time.time(),
            }))
            r.expire(hash_key, _REDIS_TTL_S)
        except Exception:
            pass

    def _parse_result(self, data: Dict[str, Any]) -> SubAgentResult:
        return SubAgentResult(
            child_id=data.get("child_id", ""),
            specialty=data.get("specialty", ""),
            target=data.get("target", ""),
            completed=data.get("completed", "0") == "1",
            findings=json.loads(data.get("findings", "[]")),
            evidence=json.loads(data.get("evidence", "[]")),
            duration_s=float(data.get("duration_s", 0)),
            error=data.get("error") or None,
        )

    async def process_collab_specialist_requests(self) -> List[str]:
        """
        Check the collaboration board for specialist requests from other agents
        and spawn sub-agents accordingly.

        Returns list of spawned child_ids.
        """
        spawned: List[str] = []
        try:
            from apps.unified_agent.collab_board import CollaborationBoard
            board = CollaborationBoard(
                run_id=self.run_id,
                agent_id=self.parent_id,
                redis_url=self._redis_url,
            )
            requests = board.consume_specialist_requests(count=5)
            for req in requests:
                if req.specialty not in SPECIALTIES:
                    logger.info(
                        "[spawner] Ignoring collab request for unknown specialty %r",
                        req.specialty,
                    )
                    continue
                spawn_req = SpawnRequest(
                    specialty=req.specialty,
                    target=req.target,
                    context=req.context,
                    priority=req.priority,
                )
                child_id = await self.spawn_specialist(spawn_req)
                if child_id:
                    spawned.append(child_id)
                    logger.info(
                        "[spawner] Spawned specialist %s for collab request from %s",
                        req.specialty, req.requesting_agent_id,
                    )
        except Exception as exc:
            logger.debug("[spawner] collab specialist processing failed: %s", exc)

        return spawned

    def _get_redis(self):
        if self._redis is not None:
            return self._redis
        if not self._redis_url:
            return None
        try:
            global _REDIS_POOL
            from redis import ConnectionPool, Redis
            if _REDIS_POOL is None:
                _REDIS_POOL = ConnectionPool.from_url(
                    self._redis_url, decode_responses=True, max_connections=4,
                )
            self._redis = Redis(connection_pool=_REDIS_POOL)
        except Exception as exc:
            logger.debug("[spawner] Redis unavailable: %s", exc)
        return self._redis
