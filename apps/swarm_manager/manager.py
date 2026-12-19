"""
Swarm Manager - Coordinates autonomous agent pool.

This is NOT a task queue. It's a coordinator that:
1. Auto-creates runs for each enabled program
2. Spawns agents with RUN_ID to work on those runs
3. Recycles runs when they complete (continuous hunting)
4. Routes findings to validator pool

Architecture note: Uses HTTP calls to vext-api instead of direct DB access,
since the agent image doesn't include all API models.

Agents don't know about programs - they just work on their assigned RUN_ID.
The swarm manager handles all program -> run -> agent orchestration.
"""
import asyncio
import logging
import os
import ipaddress
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional
from uuid import uuid4
import aiohttp

logger = logging.getLogger(__name__)

# Configuration
HEARTBEAT_TIMEOUT_SECONDS = int(os.getenv("AGENT_HEARTBEAT_TIMEOUT", "120"))
HEALTH_CHECK_INTERVAL_SECONDS = int(os.getenv("SWARM_HEALTH_CHECK_INTERVAL", "30"))
DEFAULT_AGENT_COUNT = int(os.getenv("DEFAULT_AGENT_COUNT", "2"))  # Agents per program
MAX_AGENT_COUNT = int(os.getenv("MAX_AGENT_COUNT", "200"))
AGENTS_PER_RUN = int(os.getenv("AGENTS_PER_RUN", "2"))  # Agents spawned per run
# API URL for fetching programs and managing findings
VEXT_API_URL = os.getenv("VEXT_API_URL", "http://vext-api.vext.svc.cluster.local:8000")


class SwarmManager:
    """
    Coordinates the autonomous agent swarm.

    For each enabled program:
    1. Ensures there's an active run
    2. Spawns agents with RUN_ID to work on that run
    3. When run completes, creates a new run (continuous hunting)

    Agents don't know about programs - they just work on their RUN_ID.
    """

    def __init__(self, k8s_client=None):
        self.k8s = k8s_client or self._load_k8s_client()
        self.core_v1 = self._load_core_client()
        self.batch_v1 = self._load_batch_client()
        self.networking_v1 = self._load_networking_client()
        self.namespace = os.getenv("AGENT_NAMESPACE", "vext-runs")
        self.agent_image = os.getenv("AGENT_IMAGE", "123456789012.dkr.ecr.us-east-1.amazonaws.com/vext/agent:v16-stable")
        self.operator_image = os.getenv("OPERATOR_IMAGE", self.agent_image)
        self.api_url = VEXT_API_URL
        self._running = False
        self._http_session: Optional[aiohttp.ClientSession] = None
        # Track active runs per program: {program_id: run_id}
        self._active_runs: Dict[str, str] = {}

    def _load_k8s_client(self):
        """Load Kubernetes AppsV1 client."""
        try:
            from kubernetes import client, config
            config.load_incluster_config()
            return client.AppsV1Api()
        except Exception:
            from kubernetes import client, config
            config.load_kube_config()
            return client.AppsV1Api()

    def _load_core_client(self):
        """Load Kubernetes CoreV1 client."""
        try:
            from kubernetes import client, config
            config.load_incluster_config()
            return client.CoreV1Api()
        except Exception:
            from kubernetes import client, config
            config.load_kube_config()
            return client.CoreV1Api()

    def _load_batch_client(self):
        """Load Kubernetes BatchV1 client for Jobs."""
        try:
            from kubernetes import client, config
            config.load_incluster_config()
            return client.BatchV1Api()
        except Exception:
            from kubernetes import client, config
            config.load_kube_config()
            return client.BatchV1Api()

    def _load_networking_client(self):
        """Load Kubernetes NetworkingV1 client for NetworkPolicies."""
        try:
            from kubernetes import client, config
            config.load_incluster_config()
            return client.NetworkingV1Api()
        except Exception:
            from kubernetes import client, config
            config.load_kube_config()
            return client.NetworkingV1Api()

    async def _get_http_session(self) -> aiohttp.ClientSession:
        """Get or create HTTP session for API calls with internal token auth."""
        if self._http_session is None or self._http_session.closed:
            # Include internal service token for authenticated API calls
            headers = {}
            internal_token = os.getenv("INTERNAL_SERVICE_TOKEN")
            if internal_token:
                headers["X-Internal-Token"] = internal_token
            self._http_session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=30),
                headers=headers
            )
        return self._http_session

    async def run_forever(self):
        """Main loop - monitor and maintain agent pool."""
        self._running = True
        logger.info("Swarm Manager starting - continuous hunting mode...")
        logger.info(f"API URL: {self.api_url}")
        logger.info(f"Agent image: {self.agent_image}")
        logger.info(f"Agents per run: {AGENTS_PER_RUN}")

        while self._running:
            try:
                # 1. Get all programs with monitoring enabled
                programs = await self._get_monitored_programs()
                logger.info(f"Processing {len(programs)} enabled programs")

                for program in programs:
                    program_id = str(program.get("id", ""))
                    program_name = program.get("name", "Unknown")
                    active_session_id = program.get("active_session_id")
                    if active_session_id:
                        active_session_id = str(active_session_id)
                    if not program_id:
                        continue

                    # 2. Ensure there's an active run for this program
                    run_id = await self._ensure_active_run(program_id, program_name, active_session_id)
                    if not run_id:
                        logger.warning(f"Could not get/create run for program {program_name}")
                        # Small delay to avoid rate limiting even on failures
                        await asyncio.sleep(1)
                        continue

                    # 3. Ensure agents are running for this run
                    await self._ensure_agents_for_run(run_id, program_id, program_name)

                    # Delay between programs to avoid API rate limits (100/min)
                    await asyncio.sleep(2)

                # 4. Check for completed runs and recycle them
                await self._recycle_completed_runs()

                # 5. Route any pending findings to validators
                await self._route_findings_to_validators()

                # 6. Clean up completed/failed jobs to prevent quota exhaustion
                self._cleanup_completed_jobs()

            except Exception as e:
                logger.error(f"Swarm Manager error: {e}", exc_info=True)

            await asyncio.sleep(HEALTH_CHECK_INTERVAL_SECONDS)

    async def _ensure_active_run(self, program_id: str, program_name: str, active_session_id: Optional[str] = None) -> Optional[str]:
        """
        Ensure there's an active run for this program.
        Returns the run_id if successful, None otherwise.

        Uses the active_session_id from the program data if available,
        otherwise calls enable-monitoring to create a new run.
        """
        # Check if we already have an active run cached
        if program_id in self._active_runs:
            run_id = self._active_runs[program_id]
            # Verify it's still active
            run_status = await self._get_run_status(run_id)
            if run_status in ("QUEUED", "RUNNING"):
                return run_id
            else:
                # Run completed, remove from cache
                logger.info(f"Run {run_id[:8]} for {program_name} is {run_status}, will create new run")
                del self._active_runs[program_id]

        # If program has an active_session_id, use it
        if active_session_id:
            run_status = await self._get_run_status(active_session_id)
            if run_status in ("QUEUED", "RUNNING"):
                self._active_runs[program_id] = active_session_id
                logger.info(f"Using existing session {active_session_id[:8]} for {program_name}")
                return active_session_id

        # Call enable-monitoring endpoint to create/ensure a run
        run_id = await self._enable_monitoring_for_program(program_id, program_name)
        if run_id:
            self._active_runs[program_id] = run_id
            logger.info(f"Enabled monitoring for {program_name}, run {run_id[:8]}")
        return run_id

    async def _get_run_status(self, run_id: str) -> str:
        """Get the status of a run using internal endpoint."""
        try:
            session = await self._get_http_session()
            # Use internal endpoint that accepts X-Internal-Token
            async with session.get(f"{self.api_url}/api/v1/internal/runs/{run_id}") as resp:
                if resp.status == 200:
                    run = await resp.json()
                    return run.get("status", "UNKNOWN")
                logger.warning(f"Get run status returned {resp.status} for run {run_id}")
                return "UNKNOWN"
        except Exception as e:
            logger.warning(f"Could not get run status: {e}")
            return "UNKNOWN"

    async def _get_run_scope(self, run_id: str) -> dict:
        """Fetch run scope snapshot from internal endpoint."""
        try:
            session = await self._get_http_session()
            async with session.get(f"{self.api_url}/api/v1/internal/runs/{run_id}") as resp:
                if resp.status == 200:
                    run = await resp.json()
                    return run.get("scope") or {}
        except Exception as e:
            logger.debug(f"Could not fetch run scope: {e}")
        return {}

    @staticmethod
    def _extract_allowed_cidrs(scope_json: dict) -> list[str]:
        targets_raw = scope_json.get("targets", []) or []
        assets_raw = scope_json.get("assets", []) or []
        values: list[str] = []
        for item in targets_raw + assets_raw:
            if isinstance(item, dict):
                value = item.get("value") or item.get("target") or item.get("host")
                if value:
                    values.append(str(value))
            elif isinstance(item, str):
                values.append(item)

        cidrs: list[str] = []
        for value in values:
            value = value.strip()
            try:
                if "/" in value:
                    ipaddress.ip_network(value, strict=False)
                    cidrs.append(value)
                else:
                    ip_val = ipaddress.ip_address(value)
                    cidrs.append(f"{ip_val}/32")
            except ValueError:
                continue
        return cidrs

    async def _get_active_run_for_program(self, program_id: str) -> Optional[Dict]:
        """Check if there's an existing active run for this program."""
        try:
            session = await self._get_http_session()
            # Get runs for this project and filter by status
            async with session.get(
                f"{self.api_url}/api/v1/projects/{program_id}/runs",
                params={"status": "RUNNING", "limit": 1}
            ) as resp:
                if resp.status == 200:
                    runs = await resp.json()
                    if runs and len(runs) > 0:
                        return runs[0]
            # Also check QUEUED
            async with session.get(
                f"{self.api_url}/api/v1/projects/{program_id}/runs",
                params={"status": "QUEUED", "limit": 1}
            ) as resp:
                if resp.status == 200:
                    runs = await resp.json()
                    if runs and len(runs) > 0:
                        return runs[0]
        except Exception as e:
            logger.warning(f"Could not check for active runs: {e}")
        return None

    async def _enable_monitoring_for_program(self, program_id: str, program_name: str) -> Optional[str]:
        """
        Call enable-monitoring endpoint to create/ensure a continuous run.

        This endpoint handles all the complexity of:
        - Creating system project/scope if needed
        - Creating and enqueuing the run
        - Setting up the executor
        """
        try:
            session = await self._get_http_session()
            async with session.post(
                f"{self.api_url}/api/v1/bug-bounty/programs/{program_id}/enable-monitoring"
            ) as resp:
                if resp.status in (200, 201):
                    result = await resp.json()
                    # The endpoint returns the updated program with active_session_id
                    active_session_id = result.get("active_session_id")
                    if active_session_id:
                        logger.info(f"Monitoring enabled for {program_name}, session={active_session_id[:8] if active_session_id else 'N/A'}")
                        return str(active_session_id)
                    else:
                        logger.warning(f"enable-monitoring succeeded but no active_session_id returned for {program_name}")
                else:
                    error = await resp.text()
                    logger.error(f"Failed to enable monitoring for {program_name}: {resp.status} - {error}")
        except Exception as e:
            logger.error(f"Could not enable monitoring for {program_name}: {e}")
        return None

    async def _ensure_agents_for_run(self, run_id: str, program_id: str, program_name: str):
        """Ensure agents are running for this run."""
        # Check how many agent Jobs are running for this run
        running_agents = self._count_agent_jobs(run_id)
        target_agents = AGENTS_PER_RUN

        if running_agents < target_agents:
            agents_to_spawn = target_agents - running_agents
            logger.info(f"Spawning {agents_to_spawn} agents for run {run_id[:8]} ({program_name})")
            for _ in range(agents_to_spawn):
                self._spawn_agent_job(run_id, program_id)

        # Ensure operator pod exists for this run
        if self._count_operator_jobs(run_id) == 0:
            scope_json = await self._get_run_scope(run_id)
            allowed_cidrs = self._extract_allowed_cidrs(scope_json)
            self._spawn_operator_job(run_id, program_id, allowed_cidrs)

    def _count_agent_jobs(self, run_id: str) -> int:
        """Count running agent Jobs for a run."""
        try:
            jobs = self.batch_v1.list_namespaced_job(
                namespace=self.namespace,
                label_selector=f"run-id={run_id[:8]}"
            )
            # Count jobs that are active (not completed/failed)
            active = 0
            for job in jobs.items:
                if job.status.active and job.status.active > 0:
                    active += job.status.active
            return active
        except Exception as e:
            logger.warning(f"Could not count agent jobs: {e}")
            return 0

    def _count_operator_jobs(self, run_id: str) -> int:
        """Count running operator Jobs for a run."""
        try:
            jobs = self.batch_v1.list_namespaced_job(
                namespace=self.namespace,
                label_selector=f"run-id={run_id[:8]},role=operator"
            )
            active = 0
            for job in jobs.items:
                if job.status.active and job.status.active > 0:
                    active += job.status.active
            return active
        except Exception as e:
            logger.warning(f"Could not count operator jobs: {e}")
            return 0

    def _ensure_operator_network_policy(self, run_id: str, allowed_cidrs: list[str]):
        """Create a default-deny egress NetworkPolicy for operator pods."""
        from kubernetes import client
        policy_name = f"vext-operator-{run_id[:8]}-egress"
        try:
            self.networking_v1.read_namespaced_network_policy(policy_name, self.namespace)
            return
        except Exception:
            pass

        egress_rules = []
        egress_rules.append(
            client.V1NetworkPolicyEgressRule(
                to=[client.V1NetworkPolicyPeer(namespace_selector=client.V1LabelSelector(match_labels={}), pod_selector=client.V1LabelSelector(match_labels={"k8s-app": "kube-dns"}))],
                ports=[client.V1NetworkPolicyPort(protocol="UDP", port=53), client.V1NetworkPolicyPort(protocol="TCP", port=53)],
            )
        )

        api_namespace = os.getenv("OPERATOR_API_NAMESPACE", self.namespace)
        egress_rules.append(
            client.V1NetworkPolicyEgressRule(
                to=[client.V1NetworkPolicyPeer(namespace_selector=client.V1LabelSelector(match_labels={"kubernetes.io/metadata.name": api_namespace}), pod_selector=client.V1LabelSelector(match_labels={"app.kubernetes.io/name": "vext-api"}))],
                ports=[client.V1NetworkPolicyPort(protocol="TCP", port=8000)],
            )
        )

        minio_namespace = os.getenv("OPERATOR_MINIO_NAMESPACE", self.namespace)
        egress_rules.append(
            client.V1NetworkPolicyEgressRule(
                to=[client.V1NetworkPolicyPeer(namespace_selector=client.V1LabelSelector(match_labels={"kubernetes.io/metadata.name": minio_namespace}), pod_selector=client.V1LabelSelector(match_labels={"app.kubernetes.io/name": "minio"}))],
                ports=[client.V1NetworkPolicyPort(protocol="TCP", port=9000)],
            )
        )

        for cidr in allowed_cidrs:
            egress_rules.append(
                client.V1NetworkPolicyEgressRule(
                    to=[client.V1NetworkPolicyPeer(ip_block=client.V1IPBlock(cidr=cidr))],
                    ports=[client.V1NetworkPolicyPort(protocol="TCP", port=80), client.V1NetworkPolicyPort(protocol="TCP", port=443)],
                )
            )

        if os.getenv("OPERATOR_ALLOW_INTERNET_EGRESS", "false").lower() == "true":
            egress_rules.append(
                client.V1NetworkPolicyEgressRule(
                    to=[client.V1NetworkPolicyPeer(ip_block=client.V1IPBlock(cidr="0.0.0.0/0", _except=["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"]))],
                    ports=[client.V1NetworkPolicyPort(protocol="TCP", port=80), client.V1NetworkPolicyPort(protocol="TCP", port=443)],
                )
            )

        policy = client.V1NetworkPolicy(
            api_version="networking.k8s.io/v1",
            kind="NetworkPolicy",
            metadata=client.V1ObjectMeta(name=policy_name, namespace=self.namespace),
            spec=client.V1NetworkPolicySpec(
                pod_selector=client.V1LabelSelector(match_labels={"app": "vext-operator", "run-id": run_id[:8]}),
                policy_types=["Egress"],
                egress=egress_rules,
            ),
        )
        try:
            self.networking_v1.create_namespaced_network_policy(self.namespace, policy)
        except Exception as e:
            logger.warning(f"Failed to create operator network policy: {e}")

    def _spawn_operator_job(self, run_id: str, program_id: str, allowed_cidrs: list[str]):
        """Spawn an operator shell Job for a run."""
        from kubernetes import client

        job_name = f"vext-operator-{run_id[:8]}-{uuid4().hex[:6]}"
        self._ensure_operator_network_policy(run_id, allowed_cidrs)

        env_vars = [
            client.V1EnvVar(name="RUN_ID", value=run_id),
            client.V1EnvVar(name="PROGRAM_ID", value=program_id),
            client.V1EnvVar(name="CONTROL_PLANE_INTERNAL_URL", value=self.api_url),
            client.V1EnvVar(
                name="INTERNAL_SERVICE_TOKEN",
                value_from=client.V1EnvVarSource(
                    secret_key_ref=client.V1SecretKeySelector(
                        name="vext-agent-secrets",
                        key="INTERNAL_SERVICE_TOKEN",
                        optional=False,
                    )
                ),
            ),
            client.V1EnvVar(name="OPERATOR_SHELL_USE_PTY", value=os.getenv("OPERATOR_SHELL_USE_PTY", "true")),
            client.V1EnvVar(name="OPERATOR_SHELL_MAX_RUNTIME_SEC", value=os.getenv("OPERATOR_SHELL_MAX_RUNTIME_SEC", "300")),
            client.V1EnvVar(name="PYTHONDONTWRITEBYTECODE", value="1"),
            client.V1EnvVar(name="HOME", value="/work"),
        ]

        container = client.V1Container(
            name="operator-shell",
            image=self.operator_image,
            image_pull_policy="Always",
            command=["python", "-m", "apps.operator_shell_server"],
            env=env_vars,
            resources=client.V1ResourceRequirements(
                requests={"cpu": "250m", "memory": "512Mi"},
                limits={"cpu": "1", "memory": "2Gi"},
            ),
            security_context=client.V1SecurityContext(
                run_as_non_root=True,
                run_as_user=1000,
                allow_privilege_escalation=False,
                read_only_root_filesystem=True,
                capabilities=client.V1Capabilities(drop=["ALL"]),
            ),
            volume_mounts=[
                client.V1VolumeMount(name="workdir", mount_path="/work"),
                client.V1VolumeMount(name="tmp", mount_path="/tmp"),
            ],
        )

        pod_spec = client.V1PodSpec(
            containers=[container],
            restart_policy="Never",
            service_account_name="vext-operator",
            automount_service_account_token=False,
            security_context=client.V1PodSecurityContext(
                run_as_non_root=True,
                run_as_user=1000,
                run_as_group=1000,
                fs_group=1000,
                seccomp_profile=client.V1SeccompProfile(type="RuntimeDefault"),
            ),
            volumes=[
                client.V1Volume(name="workdir", empty_dir=client.V1EmptyDirVolumeSource()),
                client.V1Volume(name="tmp", empty_dir=client.V1EmptyDirVolumeSource()),
            ],
        )

        template = client.V1PodTemplateSpec(
            metadata=client.V1ObjectMeta(
                labels={
                    "app": "vext-operator",
                    "run-id": run_id[:8],
                    "program-id": program_id[:8],
                    "role": "operator",
                    "managed-by": "swarm-manager",
                }
            ),
            spec=pod_spec,
        )

        job_spec = client.V1JobSpec(
            template=template,
            backoff_limit=0,
            ttl_seconds_after_finished=300,
        )

        job = client.V1Job(
            api_version="batch/v1",
            kind="Job",
            metadata=client.V1ObjectMeta(
                name=job_name,
                labels={
                    "app": "vext-operator",
                    "run-id": run_id[:8],
                    "program-id": program_id[:8],
                    "role": "operator",
                    "managed-by": "swarm-manager",
                }
            ),
            spec=job_spec,
        )

        try:
            self.batch_v1.create_namespaced_job(namespace=self.namespace, body=job)
            logger.info(f"Spawned operator job {job_name}")
        except Exception as e:
            logger.error(f"Failed to spawn operator job: {e}")

    def _cleanup_completed_jobs(self) -> int:
        """Delete completed/failed jobs to prevent quota exhaustion."""
        try:
            jobs = self.batch_v1.list_namespaced_job(namespace=self.namespace)
            deleted = 0
            for job in jobs.items:
                # Delete if completed (succeeded or failed)
                is_complete = (job.status.succeeded and job.status.succeeded > 0) or \
                              (job.status.failed and job.status.failed > 0)
                if is_complete:
                    try:
                        self.batch_v1.delete_namespaced_job(
                            name=job.metadata.name,
                            namespace=self.namespace,
                            propagation_policy="Background"
                        )
                        deleted += 1
                    except Exception as del_e:
                        logger.debug(f"Could not delete job {job.metadata.name}: {del_e}")
            if deleted > 0:
                logger.info(f"Cleaned up {deleted} completed/failed jobs")
            return deleted
        except Exception as e:
            logger.warning(f"Job cleanup failed: {e}")
            return 0

    def _spawn_agent_job(self, run_id: str, program_id: str):
        """Spawn a single agent Job for a run."""
        from kubernetes import client

        job_name = f"vext-agent-{run_id[:8]}-{uuid4().hex[:6]}"

        # Get env vars from ConfigMap/Secrets if they exist
        env_vars = [
            client.V1EnvVar(name="RUN_ID", value=run_id),
            client.V1EnvVar(name="PROGRAM_ID", value=program_id),
            client.V1EnvVar(name="CONTROL_PLANE_INTERNAL_URL", value=self.api_url),
            client.V1EnvVar(name="VEXT_API_URL", value=self.api_url),
            # Get INTERNAL_SERVICE_TOKEN from secret
            client.V1EnvVar(
                name="INTERNAL_SERVICE_TOKEN",
                value_from=client.V1EnvVarSource(
                    secret_key_ref=client.V1SecretKeySelector(
                        name="vext-agent-secrets",
                        key="INTERNAL_SERVICE_TOKEN",
                        optional=False  # Required for agents to work
                    )
                )
            ),
            # No proxy - direct connections for authorized bug bounty testing
            # LLM config
            client.V1EnvVar(name="VEXT_LLM_PROVIDER", value="bedrock"),
            client.V1EnvVar(name="AWS_REGION", value="us-east-1"),
        ]

        container = client.V1Container(
            name="agent",
            image=self.agent_image,
            image_pull_policy="Always",
            command=["python", "-m", "apps.unified_agent_entrypoint"],
            env=env_vars,
            resources=client.V1ResourceRequirements(
                requests={"cpu": "100m", "memory": "256Mi"},  # Reduced for higher density
                limits={"cpu": "1", "memory": "2Gi"}
            ),
        )

        pod_spec = client.V1PodSpec(
            containers=[container],
            restart_policy="Never",  # Jobs don't restart
            service_account_name="vext-agent",
        )

        template = client.V1PodTemplateSpec(
            metadata=client.V1ObjectMeta(
                labels={
                    "app": "vext-agent",
                    "run-id": run_id[:8],
                    "program-id": program_id[:8],
                    "managed-by": "swarm-manager"
                }
            ),
            spec=pod_spec
        )

        job_spec = client.V1JobSpec(
            template=template,
            backoff_limit=0,  # Don't retry failed jobs
            ttl_seconds_after_finished=300,  # Clean up completed jobs after 5 min
        )

        job = client.V1Job(
            api_version="batch/v1",
            kind="Job",
            metadata=client.V1ObjectMeta(
                name=job_name,
                labels={
                    "app": "vext-agent",
                    "run-id": run_id[:8],
                    "program-id": program_id[:8],
                    "managed-by": "swarm-manager"
                }
            ),
            spec=job_spec
        )

        try:
            self.batch_v1.create_namespaced_job(namespace=self.namespace, body=job)
            logger.info(f"Spawned agent job {job_name}")
        except Exception as e:
            logger.error(f"Failed to spawn agent job: {e}")

    async def _recycle_completed_runs(self):
        """Check for completed runs and remove them from cache so new runs get created."""
        for program_id in list(self._active_runs.keys()):
            run_id = self._active_runs[program_id]
            status = await self._get_run_status(run_id)
            if status not in ("QUEUED", "RUNNING"):
                logger.info(f"Run {run_id[:8]} completed with status {status}, will create new run next cycle")
                del self._active_runs[program_id]

    async def ensure_agent_count(self, program_id: str, target_count: int):
        """
        DEPRECATED - Now using Jobs instead of Deployments.
        Kept for backwards compatibility but does nothing.
        """
        pass  # Now handled by _ensure_agents_for_run

    def _get_deployment(self, name: str):
        """Get deployment by name, or None if not found."""
        try:
            return self.k8s.read_namespaced_deployment(name, self.namespace)
        except Exception:
            return None

    def _scale_deployment(self, name: str, replicas: int):
        """Scale deployment to desired replicas."""
        from kubernetes import client

        body = {"spec": {"replicas": replicas}}
        self.k8s.patch_namespaced_deployment_scale(
            name=name,
            namespace=self.namespace,
            body=body
        )

    def _create_agent_pool_deployment(self, program_id: str, replicas: int):
        """Create a new agent pool deployment for a program."""
        from kubernetes import client

        deployment_name = f"vext-agent-pool-{program_id[:8]}"

        # Container spec
        container = client.V1Container(
            name="agent",
            image=self.agent_image,
            image_pull_policy="IfNotPresent",
            env=[
                client.V1EnvVar(name="AGENT_MODE", value="autonomous"),
                client.V1EnvVar(name="PROGRAM_ID", value=program_id),
                client.V1EnvVar(name="SWARM_MANAGER_URL", value=os.getenv("SWARM_MANAGER_URL", "http://vext-swarm-manager:8080")),
            ],
            resources=client.V1ResourceRequirements(
                requests={"cpu": "100m", "memory": "256Mi"},  # Reduced for higher density
                limits={"cpu": "1", "memory": "2Gi"}
            ),
            liveness_probe=client.V1Probe(
                http_get=client.V1HTTPGetAction(path="/health/live", port=8080),
                initial_delay_seconds=60,
                period_seconds=30,
                failure_threshold=3
            ),
            readiness_probe=client.V1Probe(
                http_get=client.V1HTTPGetAction(path="/health/ready", port=8080),
                initial_delay_seconds=10,
                period_seconds=10,
                failure_threshold=3
            )
        )

        # Pod template
        template = client.V1PodTemplateSpec(
            metadata=client.V1ObjectMeta(
                labels={
                    "app": "vext-agent-pool",
                    "program-id": program_id[:8],
                    "vext/role": "autonomous-agent"
                }
            ),
            spec=client.V1PodSpec(
                containers=[container],
                restart_policy="Always",
                service_account_name="vext-agent",  # Allows K8s API access
            )
        )

        # Deployment spec
        spec = client.V1DeploymentSpec(
            replicas=replicas,
            selector=client.V1LabelSelector(
                match_labels={
                    "app": "vext-agent-pool",
                    "program-id": program_id[:8]
                }
            ),
            template=template,
            strategy=client.V1DeploymentStrategy(
                type="RollingUpdate",
                rolling_update=client.V1RollingUpdateDeployment(
                    max_surge=5,
                    max_unavailable=2
                )
            )
        )

        deployment = client.V1Deployment(
            api_version="apps/v1",
            kind="Deployment",
            metadata=client.V1ObjectMeta(
                name=deployment_name,
                labels={
                    "app": "vext-agent-pool",
                    "program-id": program_id[:8],
                    "managed-by": "swarm-manager"
                }
            ),
            spec=spec
        )

        self.k8s.create_namespaced_deployment(
            namespace=self.namespace,
            body=deployment
        )
        logger.info(f"Created deployment {deployment_name} with {replicas} replicas")

    async def _get_monitored_programs(self) -> List[Dict]:
        """Get all bug bounty programs with monitoring enabled via API."""
        try:
            session = await self._get_http_session()
            async with session.get(f"{self.api_url}/api/v1/bug-bounty/programs/enabled") as resp:
                if resp.status == 200:
                    programs = await resp.json()
                    logger.info(f"Fetched {len(programs)} enabled programs from API")
                    return programs
                else:
                    logger.warning(f"API returned status {resp.status} for programs")
                    return []
        except Exception as e:
            logger.warning(f"Could not fetch programs from API: {e}")
            return []

    async def _handle_dead_agents(self):
        """Detect agents with stale heartbeats and let K8s handle restart."""
        # K8s liveness probes handle this automatically
        # We just log for monitoring
        pass

    async def _route_findings_to_validators(self):
        """Route pending findings to validator agent pool.

        Note: Validators now poll the API directly for pending findings,
        so this is mostly a no-op. We just log pending count for monitoring.
        """
        try:
            session = await self._get_http_session()
            # Check if there are pending findings via API
            async with session.get(
                f"{self.api_url}/api/v1/findings",
                params={"status": "PENDING_VALIDATION", "limit": 10}
            ) as resp:
                if resp.status == 200:
                    findings = await resp.json()
                    if findings:
                        logger.info(f"Found {len(findings)} findings pending validation")
                else:
                    logger.debug(f"Findings API returned status {resp.status}")
        except Exception as e:
            logger.debug(f"Could not check pending findings: {e}")

    async def stop(self):
        """Stop the swarm manager."""
        self._running = False
        if self._http_session and not self._http_session.closed:
            await self._http_session.close()
        logger.info("Swarm Manager stopping...")

    # --- API endpoints for agents to call ---

    async def register_agent(self, agent_id: str, program_id: str) -> Dict:
        """Called by agents when they start up."""
        logger.info(f"Agent {agent_id} registered for program {program_id}")
        return {"status": "registered", "agent_id": agent_id}

    async def heartbeat(self, agent_id: str, status: Dict) -> Dict:
        """Called by agents periodically to report health."""
        # Update agent last_heartbeat in DB
        return {"status": "ok", "next_heartbeat_in": HEARTBEAT_TIMEOUT_SECONDS // 2}

    async def report_finding(self, agent_id: str, finding: Dict) -> Dict:
        """Called by agents when they discover a potential vulnerability."""
        logger.info(f"Agent {agent_id} reported finding: {finding.get('title', 'Unknown')}")

        # Create finding via API
        try:
            session = await self._get_http_session()
            payload = {
                "project_id": finding.get("program_id"),
                "title": finding.get("title"),
                "description": finding.get("description"),
                "severity": finding.get("severity", "medium"),
                "evidence": finding.get("evidence", {}),
                "status": "PENDING_VALIDATION",
                "discovered_by_agent_id": agent_id,
            }
            async with session.post(
                f"{self.api_url}/api/v1/findings",
                json=payload
            ) as resp:
                if resp.status in (200, 201):
                    result = await resp.json()
                    return {"status": "queued", "finding_id": str(result.get("id", ""))}
                else:
                    error_text = await resp.text()
                    logger.error(f"Failed to save finding via API: {resp.status} - {error_text}")
                    return {"status": "error", "message": error_text}
        except Exception as e:
            logger.error(f"Failed to save finding: {e}")
            return {"status": "error", "message": str(e)}

    async def request_more_agents(self, program_id: str, additional_count: int) -> Dict:
        """
        Called by agents when they want more agents on a target.

        e.g., "I found a large attack surface, need reinforcements"
        """
        deployment_name = f"vext-agent-pool-{program_id[:8]}"
        deployment = self._get_deployment(deployment_name)

        if deployment:
            current = deployment.spec.replicas or 0
            new_count = min(current + additional_count, MAX_AGENT_COUNT)
            self._scale_deployment(deployment_name, new_count)
            logger.info(f"Scaled {deployment_name} from {current} to {new_count} (agent requested)")
            return {"status": "scaled", "new_count": new_count}

        return {"status": "error", "message": "Deployment not found"}


# HTTP server for health checks and API
async def start_health_server():
    """Start HTTP server for health and API endpoints."""
    from aiohttp import web

    app = web.Application()
    app.router.add_get("/health/live", lambda r: web.Response(text="OK"))
    app.router.add_get("/health/ready", lambda r: web.Response(text="OK"))

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", 8080)
    await site.start()
    logger.info("Swarm Manager health server started on port 8080")


async def main():
    """Main entry point for swarm manager."""
    import os

    logging.basicConfig(level=logging.INFO)
    logger.info("Starting Swarm Manager...")
    logger.info(f"API URL: {VEXT_API_URL}")
    logger.info(f"Agent image: {os.getenv('AGENT_IMAGE', 'default')}")

    # Start health server
    await start_health_server()

    # Create swarm manager (no DB session needed - uses API)
    manager = SwarmManager()

    # Main loop - coordinate agent pools for all enabled programs
    await manager.run_forever()


if __name__ == "__main__":
    asyncio.run(main())
