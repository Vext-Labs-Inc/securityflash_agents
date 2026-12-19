"""Kubernetes Job launcher for tool executions."""
import os
import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# mitmproxy sidecar image — pinned version for reproducibility
MITMPROXY_SIDECAR_IMAGE = os.getenv("MITMPROXY_SIDECAR_IMAGE", "mitmproxy/mitmproxy:10.2.4")


def _build_mitmproxy_sidecar(
    env_vars: Dict[str, str],
) -> Tuple[Optional["client.V1Container"], List["client.V1Volume"], List["client.V1VolumeMount"]]:
    """Build mitmproxy sidecar container, volumes, and volume mounts.

    Returns (sidecar_container, volumes, volume_mounts_for_main_container).
    If MITMPROXY_SIDECAR_ENABLED is not 'true', returns (None, [], []).
    """
    if env_vars.get("MITMPROXY_SIDECAR_ENABLED", "").lower() != "true":
        return None, [], []

    from kubernetes import client

    # Shared emptyDir for traffic capture + CA cert exchange
    mitm_data_volume = client.V1Volume(
        name="mitm-data",
        empty_dir=client.V1EmptyDirVolumeSource(size_limit="256Mi"),
    )

    # ConfigMap with the mitmproxy addon script
    mitm_addon_volume = client.V1Volume(
        name="mitm-addon",
        config_map=client.V1ConfigMapVolumeSource(
            name="vext-mitmproxy-addon",
            optional=True,  # Don't block pod start if ConfigMap missing
        ),
    )

    # Volume mounts for the main agent container
    main_volume_mounts = [
        client.V1VolumeMount(name="mitm-data", mount_path="/mitm-data"),
    ]

    # Sidecar container
    # v94: Run mitmdump with addon if available, plain proxy if not.
    # ConfigMap vext-mitmproxy-addon is optional — missing in per-run namespaces
    # when RC was spawned before the ConfigMap copy fix (v93b).
    sidecar = client.V1Container(
        name="mitmproxy",
        image=MITMPROXY_SIDECAR_IMAGE,
        image_pull_policy="IfNotPresent",
        command=["sh", "-c"],
        args=[
            "if [ -f /mitm-addon/mitmproxy_addon.py ]; then "
            "  exec mitmdump --listen-port 8080 --set confdir=/mitm-data/.mitmproxy -s /mitm-addon/mitmproxy_addon.py; "
            "else "
            "  echo 'No addon script — running plain proxy'; "
            "  exec mitmdump --listen-port 8080 --set confdir=/mitm-data/.mitmproxy; "
            "fi"
        ],
        volume_mounts=[
            client.V1VolumeMount(name="mitm-data", mount_path="/mitm-data"),
            client.V1VolumeMount(name="mitm-addon", mount_path="/mitm-addon", read_only=True),
        ],
        resources=client.V1ResourceRequirements(
            requests={"cpu": "50m", "memory": "64Mi"},
            limits={"cpu": "200m", "memory": "256Mi"},
        ),
    )

    return sidecar, [mitm_data_volume, mitm_addon_volume], main_volume_mounts


def _wrap_command_for_mitmproxy(
    original_command: List[str],
    env_vars: Dict[str, str],
) -> List[str]:
    """Wrap agent entrypoint with CA cert installer if mitmproxy sidecar is active."""
    if env_vars.get("MITMPROXY_SIDECAR_ENABLED", "").lower() != "true":
        return original_command

    # original_command is ["python", "-m", "apps.unified_agent_entrypoint"] or similar
    # Wrap with: ["/app/docker/agent-entrypoint-wrapper.sh", "apps.unified_agent_entrypoint"]
    if len(original_command) >= 3 and original_command[0] == "python" and original_command[1] == "-m":
        return ["/app/docker/agent-entrypoint-wrapper.sh"] + original_command[2:]
    return original_command


_k8s_config_loaded = False


def _load_k8s_config():
    global _k8s_config_loaded
    if _k8s_config_loaded:
        return
    from kubernetes import config
    try:
        config.load_incluster_config()
        logger.info("Loaded in-cluster Kubernetes config")
    except Exception:
        config.load_kube_config()
        logger.info("Loaded local Kubernetes config")
    _k8s_config_loaded = True


def launch_agent_pod(
    run_id: str,
    namespace: str,
    image: str,
    env_vars: Dict[str, str],
    agent_index: int = 0,
) -> str:
    """Launch a unified agent pod for a run. Supports multiple agents per run via agent_index."""
    from kubernetes import client
    from kubernetes.client.rest import ApiException

    _load_k8s_config()

    # Multi-agent naming: vext-agent-{run_id[:8]}-{index:02d}
    # Index 0 keeps backward-compatible name for single-agent runs
    if agent_index == 0:
        job_name = f"vext-agent-{run_id[:8]}"
    else:
        job_name = f"vext-agent-{run_id[:8]}-{agent_index:02d}"

    batch_api = client.BatchV1Api()

    # Check if job already exists
    try:
        existing = batch_api.read_namespaced_job(job_name, namespace)
        active = existing.status.active or 0
        succeeded = existing.status.succeeded or 0
        failed = existing.status.failed or 0
        if active > 0:
            logger.info("Agent pod %s already running for run %s", job_name, run_id)
            return job_name
        if succeeded == 0 and failed == 0:
            # Job exists but no terminal status yet — pod may be scheduling/initializing.
            # Do NOT delete — this race condition killed running gobuster/kiterunner pods.
            logger.info("Agent pod %s exists, no terminal status yet — skipping for run %s", job_name, run_id)
            return job_name
        # Job exists and completed/failed — delete and recreate
        logger.info("Agent pod %s finished (succeeded=%d, failed=%d), recreating", job_name, succeeded, failed)
        batch_api.delete_namespaced_job(
            job_name, namespace,
            body=client.V1DeleteOptions(propagation_policy="Background"),
        )
    except ApiException as e:
        if e.status != 404:
            raise
        # Job doesn't exist, create it

    # Add agent index to env so the agent knows its identity
    env_vars_copy = dict(env_vars)
    env_vars_copy["AGENT_INDEX"] = str(agent_index)
    env_list = [client.V1EnvVar(name=k, value=str(v)) for k, v in env_vars_copy.items()]

    # Build mitmproxy sidecar if enabled
    mitmproxy_sidecar, mitm_volumes, mitm_mounts = _build_mitmproxy_sidecar(env_vars_copy)

    agent_command = _wrap_command_for_mitmproxy(
        ["python", "-m", "apps.unified_agent_entrypoint"], env_vars_copy,
    )

    container = client.V1Container(
        name="unified-agent",
        image=image,
        image_pull_policy="IfNotPresent",
        command=agent_command,
        env=env_list,
        resources=client.V1ResourceRequirements(
            requests={"cpu": "500m", "memory": "1536Mi"},
            limits={"cpu": "2", "memory": "6Gi"},
        ),
        # Security context for tools requiring raw sockets (masscan, nmap)
        security_context=client.V1SecurityContext(
            capabilities=client.V1Capabilities(
                add=["NET_ADMIN", "NET_RAW"]
            )
        ),
        volume_mounts=mitm_mounts or None,
    )

    containers = [container]
    if mitmproxy_sidecar:
        containers.append(mitmproxy_sidecar)

    # Add tolerations for agent nodes
    tolerations = [
        client.V1Toleration(
            key="workload",
            operator="Equal",
            value="agent",
            effect="NoSchedule",
        ),
        client.V1Toleration(
            key="workload",
            operator="Equal",
            value="heavy-scan",
            effect="NoSchedule",
        ),
    ]

    pod_template = client.V1PodTemplateSpec(
        metadata=client.V1ObjectMeta(
            labels={
                "app": "vext-agent",
                "vext/runId": run_id,
                "vext/role": "unified-agent",
                "vext/agentIndex": str(agent_index),
            }
        ),
        spec=client.V1PodSpec(
            restart_policy="Never",
            containers=containers,
            volumes=mitm_volumes or None,
            service_account_name="vext-agent",
            tolerations=tolerations,
            # Force onto /22 expanded agent nodes — old /24 subnets are IP-exhausted
            node_selector={"eks.amazonaws.com/nodegroup": "vext-prod-agents-expanded"},
            dns_policy="ClusterFirst",
            dns_config=client.V1PodDNSConfig(
                searches=[
                    "vext-ctf.svc.cluster.local",
                    "vext.svc.cluster.local",
                    "vext-runs.svc.cluster.local",
                    "svc.cluster.local",
                ],
                options=[client.V1PodDNSConfigOption(name="ndots", value="5")],
            ),
        ),
    )

    job_spec = client.V1JobSpec(
        template=pod_template,
        backoff_limit=1,
        # No active_deadline_seconds — runs are unlimited, orchestrator manages lifecycle
        ttl_seconds_after_finished=300,  # Auto-cleanup completed jobs after 5 min to prevent disk pressure
    )

    job = client.V1Job(
        api_version="batch/v1",
        kind="Job",
        metadata=client.V1ObjectMeta(name=job_name),
        spec=job_spec,
    )

    batch_api.create_namespaced_job(namespace=namespace, body=job)
    logger.info("Created agent pod %s (index %d) for run %s", job_name, agent_index, run_id)
    return job_name


def launch_operator_agent_pod(
    run_id: str,
    namespace: str,
    image: str,
    env_vars: Dict[str, str],
    agent_index: int = 0,
) -> str:
    """Launch an operator agent pod that executes tool chains.

    Similar to launch_agent_pod() but uses the operator_entrypoint
    which claims OPERATOR_CHAIN tasks and executes entire tool chains
    in-process. Higher resource limits since it runs multiple tools.
    """
    from kubernetes import client
    from kubernetes.client.rest import ApiException

    _load_k8s_config()

    if agent_index == 0:
        job_name = f"vext-op-agent-{run_id[:8]}"
    else:
        job_name = f"vext-op-agent-{run_id[:8]}-{agent_index:02d}"

    batch_api = client.BatchV1Api()

    try:
        existing = batch_api.read_namespaced_job(job_name, namespace)
        active = existing.status.active or 0
        succeeded = existing.status.succeeded or 0
        failed = existing.status.failed or 0
        if active > 0:
            logger.info("Operator agent pod %s already running for run %s", job_name, run_id)
            return job_name
        if succeeded == 0 and failed == 0:
            logger.info("Operator agent pod %s exists, no terminal status yet — skipping for run %s", job_name, run_id)
            return job_name
        logger.info("Operator agent pod %s finished (succeeded=%d, failed=%d), recreating", job_name, succeeded, failed)
        batch_api.delete_namespaced_job(
            job_name, namespace,
            body=client.V1DeleteOptions(propagation_policy="Background"),
        )
    except ApiException as e:
        if e.status != 404:
            raise

    env_vars_copy = dict(env_vars)
    env_vars_copy["AGENT_INDEX"] = str(agent_index)
    env_list = [client.V1EnvVar(name=k, value=str(v)) for k, v in env_vars_copy.items()]

    # Build mitmproxy sidecar if enabled
    mitmproxy_sidecar, mitm_volumes, mitm_mounts = _build_mitmproxy_sidecar(env_vars_copy)

    operator_command = _wrap_command_for_mitmproxy(
        ["python", "-m", "apps.operator_agent.operator_entrypoint"], env_vars_copy,
    )

    container = client.V1Container(
        name="operator-agent",
        image=image,
        image_pull_policy="IfNotPresent",
        command=operator_command,
        env=env_list,
        resources=client.V1ResourceRequirements(
            requests={"cpu": "1", "memory": "2Gi"},
            limits={"cpu": "4", "memory": "8Gi"},
        ),
        security_context=client.V1SecurityContext(
            capabilities=client.V1Capabilities(
                add=["NET_ADMIN", "NET_RAW"]
            )
        ),
        volume_mounts=mitm_mounts or None,
    )

    containers = [container]
    if mitmproxy_sidecar:
        containers.append(mitmproxy_sidecar)

    tolerations = [
        client.V1Toleration(
            key="workload", operator="Equal",
            value="agent", effect="NoSchedule",
        ),
        client.V1Toleration(
            key="workload", operator="Equal",
            value="heavy-scan", effect="NoSchedule",
        ),
    ]

    pod_template = client.V1PodTemplateSpec(
        metadata=client.V1ObjectMeta(
            labels={
                "app": "vext-operator-agent",
                "vext/runId": run_id,
                "vext/role": "operator-agent",
                "vext/agentIndex": str(agent_index),
            }
        ),
        spec=client.V1PodSpec(
            restart_policy="Never",
            containers=containers,
            volumes=mitm_volumes or None,
            service_account_name="vext-agent",
            tolerations=tolerations,
            # Force onto /22 expanded agent nodes — old /24 subnets are IP-exhausted
            node_selector={"eks.amazonaws.com/nodegroup": "vext-prod-agents-expanded"},
            dns_policy="ClusterFirst",
            dns_config=client.V1PodDNSConfig(
                searches=[
                    "vext-ctf.svc.cluster.local",
                    "vext.svc.cluster.local",
                    "vext-runs.svc.cluster.local",
                    "svc.cluster.local",
                ],
                options=[client.V1PodDNSConfigOption(name="ndots", value="5")],
            ),
        ),
    )

    job_spec = client.V1JobSpec(
        template=pod_template,
        backoff_limit=4,
        ttl_seconds_after_finished=300,
    )

    job = client.V1Job(
        api_version="batch/v1",
        kind="Job",
        metadata=client.V1ObjectMeta(name=job_name),
        spec=job_spec,
    )

    batch_api.create_namespaced_job(namespace=namespace, body=job)
    logger.info("Created operator agent pod %s (index %d) for run %s", job_name, agent_index, run_id)
    return job_name


def ensure_operator_network_policy(
    run_id: str,
    namespace: str,
    allowed_cidrs: list[str],
    api_namespace: str,
    api_label_selector: dict,
    minio_namespace: str,
    minio_label_selector: dict,
) -> None:
    """Create a default-deny egress NetworkPolicy for operator pods."""
    from kubernetes import client
    from kubernetes.client.rest import ApiException

    _load_k8s_config()
    policy_name = f"vext-operator-{run_id[:8]}-egress"
    networking = client.NetworkingV1Api()

    try:
        networking.read_namespaced_network_policy(policy_name, namespace)
        return
    except ApiException as exc:
        if exc.status != 404:
            raise

    egress_rules: list[client.V1NetworkPolicyEgressRule] = []

    # DNS
    egress_rules.append(
        client.V1NetworkPolicyEgressRule(
            to=[client.V1NetworkPolicyPeer(namespace_selector=client.V1LabelSelector(match_labels={}), pod_selector=client.V1LabelSelector(match_labels={"k8s-app": "kube-dns"}))],
            ports=[client.V1NetworkPolicyPort(protocol="UDP", port=53), client.V1NetworkPolicyPort(protocol="TCP", port=53)],
        )
    )

    # Control plane API
    if api_namespace:
        egress_rules.append(
            client.V1NetworkPolicyEgressRule(
                to=[client.V1NetworkPolicyPeer(namespace_selector=client.V1LabelSelector(match_labels={"kubernetes.io/metadata.name": api_namespace}), pod_selector=client.V1LabelSelector(match_labels=api_label_selector))],
                ports=[client.V1NetworkPolicyPort(protocol="TCP", port=8000)],
            )
        )

    # MinIO / artifact store
    if minio_namespace:
        egress_rules.append(
            client.V1NetworkPolicyEgressRule(
                to=[client.V1NetworkPolicyPeer(namespace_selector=client.V1LabelSelector(match_labels={"kubernetes.io/metadata.name": minio_namespace}), pod_selector=client.V1LabelSelector(match_labels=minio_label_selector))],
                ports=[client.V1NetworkPolicyPort(protocol="TCP", port=9000)],
            )
        )

    # Allowlisted target CIDRs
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
        metadata=client.V1ObjectMeta(name=policy_name),
        spec=client.V1NetworkPolicySpec(
            pod_selector=client.V1LabelSelector(match_labels={"app": "vext-operator", "vext/runId": run_id}),
            policy_types=["Egress"],
            egress=egress_rules,
        ),
    )
    networking.create_namespaced_network_policy(namespace=namespace, body=policy)
    logger.info("Created operator NetworkPolicy %s for run %s", policy_name, run_id)


def launch_recon_agent_pod(
    run_id: str,
    namespace: str,
    image: str,
    env_vars: Dict[str, str],
    agent_index: int = 0,
    agent_specialty: str = "crawl_specialist",
    agent_role: str = None,  # Deprecated, kept for backward compat
) -> str:
    """Launch a Recon agent pod for RECON stage.

    Recon agents are lightweight autonomous agents with browser + CLI tools + LLM.
    They handle reconnaissance, crawling, enumeration, and initial scanning.
    Specialty determines which discovery queues it subscribes to.
    """
    from kubernetes import client
    from kubernetes.client.rest import ApiException

    _load_k8s_config()

    # Use specialty for role if old caller passes agent_role
    if agent_role and not agent_specialty:
        agent_specialty = agent_role.lower()

    job_name = f"vext-recon-{run_id[:8]}-{agent_index:02d}"

    batch_api = client.BatchV1Api()

    # Check if job already exists
    try:
        existing = batch_api.read_namespaced_job(job_name, namespace)
        active = existing.status.active or 0
        succeeded = existing.status.succeeded or 0
        failed = existing.status.failed or 0
        if active > 0:
            logger.info("Recon agent pod %s already running for run %s", job_name, run_id)
            return job_name
        if succeeded == 0 and failed == 0:
            logger.info("Recon agent pod %s exists, no terminal status yet — skipping for run %s", job_name, run_id)
            return job_name
        logger.info("Recon agent pod %s finished (succeeded=%d, failed=%d), recreating", job_name, succeeded, failed)
        batch_api.delete_namespaced_job(
            job_name, namespace,
            body=client.V1DeleteOptions(propagation_policy="Background"),
        )
    except ApiException as e:
        if e.status != 404:
            raise

    env_vars_copy = dict(env_vars)
    env_vars_copy["AGENT_INDEX"] = str(agent_index)
    env_vars_copy["AGENT_MODE"] = "autonomous"
    env_vars_copy["AGENT_SPECIALTY"] = agent_specialty
    # Pass Redis URL for discovery queues
    redis_url = os.getenv("REDIS_URL", os.getenv("REDIS_RATE_LIMIT_URL", ""))
    if redis_url:
        env_vars_copy["REDIS_URL"] = redis_url
    env_list = [client.V1EnvVar(name=k, value=str(v)) for k, v in env_vars_copy.items()]

    # Build mitmproxy sidecar if enabled
    mitmproxy_sidecar, mitm_volumes, mitm_mounts = _build_mitmproxy_sidecar(env_vars_copy)

    recon_command = _wrap_command_for_mitmproxy(
        ["python", "-m", "apps.unified_agent.autonomous_entrypoint"], env_vars_copy,
    )

    container = client.V1Container(
        name="recon-agent",
        image=image,
        image_pull_policy="IfNotPresent",
        command=recon_command,
        env=env_list,
        resources=client.V1ResourceRequirements(
            requests={"cpu": "500m", "memory": "1536Mi"},
            limits={"cpu": "2", "memory": "6Gi"},
        ),
        security_context=client.V1SecurityContext(
            capabilities=client.V1Capabilities(
                add=["NET_ADMIN", "NET_RAW"]
            )
        ),
        volume_mounts=mitm_mounts or None,
    )

    containers = [container]
    if mitmproxy_sidecar:
        containers.append(mitmproxy_sidecar)

    tolerations = [
        client.V1Toleration(
            key="workload", operator="Equal",
            value="agent", effect="NoSchedule",
        ),
        client.V1Toleration(
            key="workload", operator="Equal",
            value="heavy-scan", effect="NoSchedule",
        ),
    ]

    pod_template = client.V1PodTemplateSpec(
        metadata=client.V1ObjectMeta(
            labels={
                "app": "vext-recon-agent",
                "vext/runId": run_id,
                "vext/role": "recon-agent",
                "vext/agentIndex": str(agent_index),
                "vext/specialty": agent_specialty,
            }
        ),
        spec=client.V1PodSpec(
            restart_policy="Never",
            containers=containers,
            volumes=mitm_volumes or None,
            service_account_name="vext-agent",
            tolerations=tolerations,
            # Force onto /22 expanded agent nodes (have IPs available)
            node_selector={"eks.amazonaws.com/nodegroup": "vext-prod-agents-expanded"},
            dns_policy="ClusterFirst",
            dns_config=client.V1PodDNSConfig(
                searches=[
                    "vext-ctf.svc.cluster.local",
                    "vext.svc.cluster.local",
                    "vext-runs.svc.cluster.local",
                    "svc.cluster.local",
                ],
                options=[client.V1PodDNSConfigOption(name="ndots", value="5")],
            ),
        ),
    )

    job_spec = client.V1JobSpec(
        template=pod_template,
        backoff_limit=1,
        ttl_seconds_after_finished=300,
    )

    job = client.V1Job(
        api_version="batch/v1",
        kind="Job",
        metadata=client.V1ObjectMeta(name=job_name),
        spec=job_spec,
    )

    batch_api.create_namespaced_job(namespace=namespace, body=job)
    logger.info("Created Recon agent pod %s (specialty=%s, index=%d) for run %s",
               job_name, agent_specialty, agent_index, run_id)
    return job_name


def launch_subspecialist_pod(
    run_id: str,
    sub_agent_id: str,
    namespace: str,
    image: str,
    subspecialty: str,
    context: Dict[str, Any],
    parent_env: Dict[str, str],
    parent_agent_id: str = "",
    timeout_minutes: int = 10,
    resource_tier: str = "light",
) -> str:
    """Launch a short-lived sub-agent pod for focused deep-dive tasks.

    Sub-agents are spawned by parent agents for specific tasks:
    - Validation (differential verification, browser-based XSS checking, etc.)
    - Recon deep-dives (WordPress enumeration, GraphQL introspection, etc.)
    - Attack escalation (SQLi data extraction, XSS PoC building, etc.)

    Key differences from parent agents:
    - Hard activeDeadlineSeconds timeout
    - Shorter TTL (120s vs 300s)
    - No mitmproxy sidecar
    - Context loaded from Redis (not env vars)
    - Sub-agent entrypoint (not autonomous_entrypoint)

    Job naming: vext-sub-{run_id[:8]}-{sub_id[-6:]}
    """
    import json as _json

    from kubernetes import client
    from kubernetes.client.rest import ApiException

    _load_k8s_config()

    job_name = f"vext-sub-{run_id[:8]}-{sub_agent_id[-6:]}"

    batch_api = client.BatchV1Api()

    # Check if job already exists
    try:
        existing = batch_api.read_namespaced_job(job_name, namespace)
        active = existing.status.active or 0
        if active > 0:
            logger.info("Sub-agent pod %s already running", job_name)
            return job_name
        logger.info("Sub-agent pod %s exists, recreating", job_name)
        batch_api.delete_namespaced_job(
            job_name, namespace,
            body=client.V1DeleteOptions(propagation_policy="Background"),
        )
    except ApiException as e:
        if e.status != 404:
            raise

    # Store context in Redis (too large for env vars)
    context_ref = f"sub_context:{run_id}:{sub_agent_id}"
    redis_url = parent_env.get("REDIS_URL", os.getenv("REDIS_URL", ""))
    if redis_url:
        try:
            import redis
            r = redis.Redis.from_url(redis_url, decode_responses=True)
            r.set(context_ref, _json.dumps(context, default=str), ex=timeout_minutes * 60 + 300)
        except Exception as e:
            logger.warning("Failed to store sub-agent context in Redis: %s", e)

    # Build env vars: inherit parent's + override for sub-agent mode
    env_vars = dict(parent_env)
    env_vars["AGENT_MODE"] = "sub_agent"
    env_vars["AGENT_SPECIALTY"] = subspecialty
    env_vars["SUB_AGENT_ID"] = sub_agent_id
    env_vars["SUB_AGENT_CONTEXT_REF"] = context_ref
    env_vars["SUB_AGENT_TIMEOUT_MINUTES"] = str(timeout_minutes)
    if redis_url:
        env_vars["REDIS_URL"] = redis_url
    env_list = [client.V1EnvVar(name=k, value=str(v)) for k, v in env_vars.items()]

    # Resource tier
    if resource_tier == "standard":
        resources = client.V1ResourceRequirements(
            requests={"cpu": "500m", "memory": "1.5Gi"},
            limits={"cpu": "2", "memory": "4Gi"},
        )
    else:  # "light"
        resources = client.V1ResourceRequirements(
            requests={"cpu": "250m", "memory": "512Mi"},
            limits={"cpu": "1", "memory": "2Gi"},
        )

    # Route to hypothesis_worker entrypoint if subspecialty matches
    if subspecialty == "hypothesis_worker":
        entrypoint_module = "apps.unified_agent.hypothesis_worker_entrypoint"
        # Map env var names for hypothesis worker compatibility
        env_vars["WORKER_ID"] = env_vars.get("SUB_AGENT_ID", sub_agent_id)
        env_vars["HYPOTHESIS_CONTEXT_REF"] = env_vars.get("SUB_AGENT_CONTEXT_REF", context_ref)
        env_vars["WORKER_TIMEOUT_MINUTES"] = env_vars.get("SUB_AGENT_TIMEOUT_MINUTES", str(timeout_minutes))
        env_list = [client.V1EnvVar(name=k, value=str(v)) for k, v in env_vars.items()]
    else:
        entrypoint_module = "apps.unified_agent.sub_agent_entrypoint"

    container = client.V1Container(
        name="sub-agent",
        image=image,
        image_pull_policy="IfNotPresent",
        command=["python", "-m", entrypoint_module],
        env=env_list,
        resources=resources,
        security_context=client.V1SecurityContext(
            capabilities=client.V1Capabilities(
                add=["NET_ADMIN", "NET_RAW"]
            )
        ),
    )

    tolerations = [
        client.V1Toleration(
            key="workload", operator="Equal",
            value="agent", effect="NoSchedule",
        ),
        client.V1Toleration(
            key="workload", operator="Equal",
            value="heavy-scan", effect="NoSchedule",
        ),
    ]

    pod_template = client.V1PodTemplateSpec(
        metadata=client.V1ObjectMeta(
            labels={
                "app": "vext-sub-agent",
                "vext/runId": run_id,
                "vext/role": "sub-agent",
                "vext/parent": parent_agent_id[:20] if parent_agent_id else "unknown",
                "vext/subspecialty": subspecialty,
            }
        ),
        spec=client.V1PodSpec(
            restart_policy="Never",
            containers=[container],
            service_account_name="vext-agent",
            tolerations=tolerations,
            node_selector={"eks.amazonaws.com/nodegroup": "vext-prod-agents-expanded"},
            dns_policy="ClusterFirst",
            dns_config=client.V1PodDNSConfig(
                searches=[
                    "vext-ctf.svc.cluster.local",
                    "vext.svc.cluster.local",
                    "vext-runs.svc.cluster.local",
                    "svc.cluster.local",
                ],
                options=[client.V1PodDNSConfigOption(name="ndots", value="5")],
            ),
            active_deadline_seconds=timeout_minutes * 60,
        ),
    )

    job_spec = client.V1JobSpec(
        template=pod_template,
        backoff_limit=0,
        ttl_seconds_after_finished=120,
        active_deadline_seconds=timeout_minutes * 60,
    )

    job = client.V1Job(
        api_version="batch/v1",
        kind="Job",
        metadata=client.V1ObjectMeta(name=job_name),
        spec=job_spec,
    )

    batch_api.create_namespaced_job(namespace=namespace, body=job)
    logger.info("Created sub-agent pod %s (subspecialty=%s, parent=%s, timeout=%dmin) for run %s",
               job_name, subspecialty, parent_agent_id[:8], timeout_minutes, run_id)
    return job_name


def launch_attack_agent_pod(
    run_id: str,
    namespace: str,
    image: str,
    env_vars: Dict[str, str],
    agent_index: int = 0,
    agent_specialty: str = "scanner",
) -> str:
    """Launch an Attack agent pod for ATTACK/RETEST stages.

    Uses the lightweight autonomous agent image (same as RECON) but with
    directed mode and higher resource limits for heavier attack tools
    (sqlmap, nuclei, dalfox, etc.).

    Job prefix: vext-attack-* (autonomous attack agents).
    """
    from kubernetes import client
    from kubernetes.client.rest import ApiException

    _load_k8s_config()

    job_name = f"vext-attack-{run_id[:8]}-{agent_index:02d}"

    batch_api = client.BatchV1Api()

    # Check if job already exists
    try:
        existing = batch_api.read_namespaced_job(job_name, namespace)
        active = existing.status.active or 0
        succeeded = existing.status.succeeded or 0
        failed = existing.status.failed or 0
        if active > 0:
            logger.info("Attack agent pod %s already running for run %s", job_name, run_id)
            return job_name, False
        if succeeded == 0 and failed == 0:
            logger.info("Attack agent pod %s exists, no terminal status yet — skipping for run %s", job_name, run_id)
            return job_name, False
        logger.info("Attack agent pod %s finished (succeeded=%d, failed=%d), recreating", job_name, succeeded, failed)
        batch_api.delete_namespaced_job(
            job_name, namespace,
            body=client.V1DeleteOptions(propagation_policy="Background"),
        )
    except ApiException as e:
        if e.status != 404:
            raise

    env_vars_copy = dict(env_vars)
    env_vars_copy["AGENT_INDEX"] = str(agent_index)
    env_vars_copy["AGENT_MODE"] = "autonomous"
    env_vars_copy["AGENT_SPECIALTY"] = agent_specialty
    # Pass Redis URL for discovery queues
    redis_url = os.getenv("REDIS_URL", os.getenv("REDIS_RATE_LIMIT_URL", ""))
    if redis_url:
        env_vars_copy["REDIS_URL"] = redis_url
    env_list = [client.V1EnvVar(name=k, value=str(v)) for k, v in env_vars_copy.items()]

    # Build mitmproxy sidecar if enabled
    mitmproxy_sidecar, mitm_volumes, mitm_mounts = _build_mitmproxy_sidecar(env_vars_copy)

    attack_command = _wrap_command_for_mitmproxy(
        ["python", "-m", "apps.unified_agent.autonomous_entrypoint"], env_vars_copy,
    )

    container = client.V1Container(
        name="attack-agent",
        image=image,
        image_pull_policy="IfNotPresent",
        command=attack_command,
        env=env_list,
        resources=client.V1ResourceRequirements(
            requests={"cpu": "500m", "memory": "1Gi"},
            limits={"cpu": "2", "memory": "6Gi"},
        ),
        security_context=client.V1SecurityContext(
            capabilities=client.V1Capabilities(
                add=["NET_ADMIN", "NET_RAW"]
            )
        ),
        volume_mounts=mitm_mounts or None,
    )

    containers = [container]
    if mitmproxy_sidecar:
        containers.append(mitmproxy_sidecar)

    tolerations = [
        client.V1Toleration(
            key="workload", operator="Equal",
            value="agent", effect="NoSchedule",
        ),
        client.V1Toleration(
            key="workload", operator="Equal",
            value="heavy-scan", effect="NoSchedule",
        ),
    ]

    pod_template = client.V1PodTemplateSpec(
        metadata=client.V1ObjectMeta(
            labels={
                "app": "vext-attack-agent",
                "vext/runId": run_id,
                "vext/role": "attack-agent",
                "vext/agentIndex": str(agent_index),
                "vext/specialty": agent_specialty,
            }
        ),
        spec=client.V1PodSpec(
            restart_policy="Never",
            containers=containers,
            volumes=mitm_volumes or None,
            service_account_name="vext-agent",
            tolerations=tolerations,
            affinity=client.V1Affinity(
                node_affinity=client.V1NodeAffinity(
                    required_during_scheduling_ignored_during_execution=client.V1NodeSelector(
                        node_selector_terms=[
                            client.V1NodeSelectorTerm(
                                match_expressions=[
                                    client.V1NodeSelectorRequirement(
                                        key="workload",
                                        operator="NotIn",
                                        values=["llm"],
                                    )
                                ]
                            )
                        ]
                    ),
                )
            ),
            dns_policy="ClusterFirst",
            dns_config=client.V1PodDNSConfig(
                searches=[
                    "vext-ctf.svc.cluster.local",
                    "vext.svc.cluster.local",
                    "vext-runs.svc.cluster.local",
                    "svc.cluster.local",
                ],
                options=[client.V1PodDNSConfigOption(name="ndots", value="5")],
            ),
        ),
    )

    job_spec = client.V1JobSpec(
        template=pod_template,
        backoff_limit=1,
        ttl_seconds_after_finished=300,
    )

    job = client.V1Job(
        api_version="batch/v1",
        kind="Job",
        metadata=client.V1ObjectMeta(name=job_name),
        spec=job_spec,
    )

    batch_api.create_namespaced_job(namespace=namespace, body=job)
    logger.info("Created Attack agent pod %s (specialty=%s, index=%d) for run %s",
               job_name, agent_specialty, agent_index, run_id)
    return job_name, True


def launch_sast_agent_pod(
    run_id: str,
    namespace: str,
    image: str,
    env_vars: Dict[str, str],
    repo_url: str,
    repo_branch: str = "main",
    repo_token: str = "",
    exclude_paths: str = "",
    agent_index: int = 0,
) -> str:
    """Launch a SAST agent pod with a git-clone init container.

    The init container (alpine/git) clones the target repository into a
    shared emptyDir volume at ``/workspace/source``.  The main container
    (standard agent image) then runs the autonomous entrypoint with
    ``AGENT_PIPELINE_STAGE=SAST`` so it only executes SAST tools
    (semgrep, bandit, trufflehog, trivy).

    Args:
        run_id: UUID of the current run.
        namespace: Kubernetes namespace (typically ``vext-runs``).
        image: Main agent container image (same as AGENT_IMAGE).
        env_vars: Base env vars (from _build_agent_env_vars).
        repo_url: Git repository URL to clone (https or ssh).
        repo_branch: Branch/tag/commit to checkout (default: ``main``).
        repo_token: Optional PAT for private repo auth.
        exclude_paths: Comma-separated dirs to exclude from SAST scans.
        agent_index: Pod index (for multi-SAST-agent runs).

    Returns:
        Kubernetes Job name.
    """
    from kubernetes import client
    from kubernetes.client.rest import ApiException

    _load_k8s_config()

    job_name = f"vext-sast-{run_id[:8]}-{agent_index:02d}"

    batch_api = client.BatchV1Api()

    # Check if job already exists
    try:
        existing = batch_api.read_namespaced_job(job_name, namespace)
        active = existing.status.active or 0
        succeeded = existing.status.succeeded or 0
        failed = existing.status.failed or 0
        if active > 0:
            logger.info("SAST agent pod %s already running for run %s", job_name, run_id)
            return job_name
        if succeeded == 0 and failed == 0:
            logger.info("SAST agent pod %s exists, no terminal status yet — skipping for run %s", job_name, run_id)
            return job_name
        logger.info("SAST agent pod %s finished (succeeded=%d, failed=%d), recreating", job_name, succeeded, failed)
        batch_api.delete_namespaced_job(
            job_name, namespace,
            body=client.V1DeleteOptions(propagation_policy="Background"),
        )
    except ApiException as e:
        if e.status != 404:
            raise

    # ── Build git-clone init container ──
    # Construct the clone URL with embedded token for private repos
    clone_url = repo_url
    if repo_token and "://" in repo_url:
        # Insert token: https://TOKEN@github.com/org/repo.git
        scheme_end = repo_url.index("://") + 3
        clone_url = f"{repo_url[:scheme_end]}{repo_token}@{repo_url[scheme_end:]}"

    # Use treeless clone (--filter=tree:0) for large repos — downloads only
    # files at HEAD, not tree objects.  Falls back to standard shallow clone
    # if the server doesn't support partial clone.
    clone_script = (
        f"echo 'Cloning {clone_url} (branch={repo_branch})...' && "
        f"git clone --depth 1 --single-branch --branch {repo_branch} "
        f"  --filter=tree:0 {clone_url} /workspace/source 2>&1 "
        f"|| git clone --depth 1 --single-branch --branch {repo_branch} "
        f"  {clone_url} /workspace/source 2>&1 "
        f"|| git clone --depth 1 --single-branch --branch master "
        f"  {clone_url} /workspace/source 2>&1 "
        f"|| git clone --depth 1 {clone_url} /workspace/source 2>&1; "
        f"if [ -d /workspace/source/.git ]; then "
        f"  echo 'Clone OK: '$(du -sh /workspace/source | cut -f1)' '$(find /workspace/source -type f | wc -l)' files'; "
        f"else "
        f"  echo 'ERROR: Clone FAILED for {clone_url}' && exit 1; "
        f"fi"
    )

    init_container = client.V1Container(
        name="git-clone",
        image="alpine/git:latest",
        image_pull_policy="IfNotPresent",
        command=["sh", "-c", clone_script],
        volume_mounts=[
            client.V1VolumeMount(name="source-code", mount_path="/workspace/source"),
        ],
        resources=client.V1ResourceRequirements(
            requests={"cpu": "200m", "memory": "512Mi"},
            limits={"cpu": "1", "memory": "4Gi"},
        ),
    )

    # ── Build main SAST agent container ──
    env_vars_copy = dict(env_vars)
    env_vars_copy["AGENT_INDEX"] = str(agent_index)
    env_vars_copy["AGENT_MODE"] = "autonomous"
    env_vars_copy["AGENT_PIPELINE_STAGE"] = "SAST"
    env_vars_copy["AGENT_SPECIALTY"] = "sast_analyst"
    env_vars_copy["SOURCE_CODE_PATH"] = "/workspace/source"
    env_vars_copy["REPO_URL"] = repo_url
    env_vars_copy["REPO_BRANCH"] = repo_branch
    if exclude_paths:
        env_vars_copy["SAST_EXCLUDE_PATHS"] = exclude_paths
    # Opus SAST triage flag
    env_vars_copy["SAST_OPUS_TRIAGE_ENABLED"] = os.getenv("SAST_OPUS_TRIAGE_ENABLED", "true")
    # Pass Redis URL for discovery queues
    redis_url = os.getenv("REDIS_URL", os.getenv("REDIS_RATE_LIMIT_URL", ""))
    if redis_url:
        env_vars_copy["REDIS_URL"] = redis_url
    env_list = [client.V1EnvVar(name=k, value=str(v)) for k, v in env_vars_copy.items()]

    container = client.V1Container(
        name="sast-agent",
        image=image,
        image_pull_policy="IfNotPresent",
        command=["python", "-m", "apps.unified_agent.autonomous_entrypoint"],
        env=env_list,
        resources=client.V1ResourceRequirements(
            requests={"cpu": "500m", "memory": "1Gi"},
            limits={"cpu": "2", "memory": "4Gi"},
        ),
        volume_mounts=[
            client.V1VolumeMount(name="source-code", mount_path="/workspace/source"),
        ],
    )

    # Shared emptyDir volume for source code (init → main)
    source_volume = client.V1Volume(
        name="source-code",
        empty_dir=client.V1EmptyDirVolumeSource(),
    )

    tolerations = [
        client.V1Toleration(
            key="workload", operator="Equal",
            value="agent", effect="NoSchedule",
        ),
        client.V1Toleration(
            key="workload", operator="Equal",
            value="heavy-scan", effect="NoSchedule",
        ),
    ]

    pod_template = client.V1PodTemplateSpec(
        metadata=client.V1ObjectMeta(
            labels={
                "app": "vext-sast-agent",
                "vext/runId": run_id,
                "vext/role": "sast-agent",
                "vext/agentIndex": str(agent_index),
                "vext/specialty": "sast_analyst",
            }
        ),
        spec=client.V1PodSpec(
            restart_policy="Never",
            init_containers=[init_container],
            containers=[container],
            volumes=[source_volume],
            service_account_name="vext-agent",
            tolerations=tolerations,
            # Force onto /22 expanded agent nodes (have IPs available)
            node_selector={"eks.amazonaws.com/nodegroup": "vext-prod-agents-expanded"},
            dns_policy="ClusterFirst",
            dns_config=client.V1PodDNSConfig(
                searches=[
                    "vext-ctf.svc.cluster.local",
                    "vext.svc.cluster.local",
                    "vext-runs.svc.cluster.local",
                    "svc.cluster.local",
                ],
                options=[client.V1PodDNSConfigOption(name="ndots", value="5")],
            ),
        ),
    )

    job_spec = client.V1JobSpec(
        template=pod_template,
        backoff_limit=1,
        ttl_seconds_after_finished=300,
    )

    job = client.V1Job(
        api_version="batch/v1",
        kind="Job",
        metadata=client.V1ObjectMeta(name=job_name),
        spec=job_spec,
    )

    batch_api.create_namespaced_job(namespace=namespace, body=job)
    logger.info("Created SAST agent pod %s (index=%d, repo=%s, branch=%s) for run %s",
               job_name, agent_index, repo_url, repo_branch, run_id)
    return job_name


def launch_run_controller_pod(
    run_id: str,
    namespace: str = "vext-runs",
    intent: str = "BUG_BOUNTY",
    image: str = "",
    env_vars: Optional[Dict[str, str]] = None,
) -> str:
    """Launch a Run Controller K8s Job for isolated per-run lifecycle management.

    Each run gets its own controller pod with activeDeadlineSeconds for hard timeout.

    Args:
        run_id: The run UUID to control.
        namespace: K8s namespace (default: vext-runs).
        intent: Engagement intent — CTF_FLAG gets shorter deadline.
        image: Container image (defaults to ORCHESTRATOR_IMAGE env var).
        env_vars: Dict of env vars to pass (DB, Redis, LLM config, etc.).
                  Required since controller runs in vext-runs namespace and
                  cannot access vext-orchestrator-secrets from vext namespace.

    Returns:
        The K8s Job name.
    """
    from kubernetes import client
    from kubernetes.client.rest import ApiException

    _load_k8s_config()

    job_name = f"vext-rc-{run_id[:8]}"
    batch_api = client.BatchV1Api()

    # Check if already exists
    try:
        existing = batch_api.read_namespaced_job(job_name, namespace)
        active = existing.status.active or 0
        if active > 0:
            logger.info("Run controller %s already running", job_name)
            return job_name
        # Finished — delete and recreate
        batch_api.delete_namespaced_job(
            job_name, namespace,
            body=client.V1DeleteOptions(propagation_policy="Background"),
        )
    except ApiException as e:
        if e.status != 404:
            raise

    if not image:
        image = os.getenv("ORCHESTRATOR_IMAGE", "")
    if not image:
        raise ValueError("ORCHESTRATOR_IMAGE env var required for run controller pods")

    # Hard timeout: CTF=45min, bug bounty=6h
    if intent == "CTF_FLAG":
        active_deadline = int(os.getenv("CTF_MAX_DURATION_MINUTES", "45")) * 60
    else:
        active_deadline = int(os.getenv("BB_MAX_DURATION_MINUTES", "360")) * 60

    # Build env list — pass all orchestrator env vars directly
    # (cross-namespace envFrom secretRef doesn't work: controller runs in
    # vext-runs but secrets are in vext namespace)
    rc_env = {
        "RUN_ID": run_id,
        "PYTHONUNBUFFERED": "1",
    }
    if env_vars:
        rc_env.update(env_vars)
    env_list = [client.V1EnvVar(name=k, value=str(v)) for k, v in rc_env.items()]

    container = client.V1Container(
        name="run-controller",
        image=image,
        image_pull_policy="IfNotPresent",
        command=["python", "-m", "apps.run_controller.entrypoint"],
        env=env_list,
        resources=client.V1ResourceRequirements(
            requests={"cpu": "100m", "memory": "256Mi"},
            limits={"cpu": "500m", "memory": "512Mi"},
        ),
    )

    pod_template = client.V1PodTemplateSpec(
        metadata=client.V1ObjectMeta(
            labels={
                "app": "vext-run-controller",
                "vext/runId": run_id,
                "vext/role": "run-controller",
            },
        ),
        spec=client.V1PodSpec(
            restart_policy="Never",
            containers=[container],
            service_account_name="vext-agent",
            # Force RC pods onto /22 expanded agent nodes (have IPs)
            node_selector={"eks.amazonaws.com/nodegroup": "vext-prod-agents-expanded"},
            tolerations=[
                client.V1Toleration(
                    key="workload",
                    operator="Equal",
                    value="agent",
                    effect="NoSchedule",
                ),
            ],
            dns_policy="ClusterFirst",
            dns_config=client.V1PodDNSConfig(
                searches=[
                    "vext.svc.cluster.local",
                    "vext-runs.svc.cluster.local",
                    "svc.cluster.local",
                ],
                options=[client.V1PodDNSConfigOption(name="ndots", value="5")],
            ),
        ),
    )

    job_spec = client.V1JobSpec(
        template=pod_template,
        backoff_limit=1,
        active_deadline_seconds=active_deadline,
        ttl_seconds_after_finished=300,
    )

    job = client.V1Job(
        api_version="batch/v1",
        kind="Job",
        metadata=client.V1ObjectMeta(
            name=job_name,
            labels={
                "app": "vext-run-controller",
                "vext/runId": run_id,
                "vext/role": "run-controller",
            },
        ),
        spec=job_spec,
    )

    batch_api.create_namespaced_job(namespace=namespace, body=job)
    logger.info(
        "Created run controller %s for run %s (intent=%s, deadline=%ds)",
        job_name, run_id, intent, active_deadline,
    )
    return job_name


def provision_run_namespace(run_id: str, run_type: str, project_id: str) -> str:
    """Create a dedicated K8s namespace for a single run. Idempotent.

    Args:
        run_id: Full UUID of the run.
        run_type: "bb" (bug bounty), "ctf", or "client".
        project_id: UUID of the project/program this run belongs to.

    Returns:
        The namespace name (vext-run-{run_id[:8]}).
    """
    from kubernetes import client
    from kubernetes.client.rest import ApiException

    ns_name = f"vext-run-{run_id[:8]}"
    if not ns_name.startswith("vext-run-"):
        raise ValueError(f"Safety check failed: invalid namespace prefix for '{ns_name}'")

    _load_k8s_config()
    core_api = client.CoreV1Api()

    # Create namespace (idempotent — 409 means already exists)
    try:
        core_api.create_namespace(client.V1Namespace(
            metadata=client.V1ObjectMeta(
                name=ns_name,
                labels={
                    "vext/runId": run_id,
                    "vext/projectId": project_id,
                    "vext/runType": run_type,
                    "app.kubernetes.io/managed-by": "vext-orchestrator",
                },
            )
        ))
        logger.info("Created namespace %s for run %s (type=%s)", ns_name, run_id[:8], run_type)
    except ApiException as e:
        if e.status != 409:
            raise
        logger.info("Namespace %s already exists, skipping creation", ns_name)

    # Create vext-agent service account with IRSA annotation (idempotent)
    irsa_arn = os.getenv("AGENT_SA_IRSA_ROLE_ARN", "")
    annotations = {"eks.amazonaws.com/role-arn": irsa_arn} if irsa_arn else {}
    try:
        core_api.create_namespaced_service_account(
            ns_name,
            client.V1ServiceAccount(
                metadata=client.V1ObjectMeta(name="vext-agent", annotations=annotations)
            ),
        )
        logger.info("Created vext-agent SA in namespace %s (irsa=%s)", ns_name, bool(irsa_arn))
    except ApiException as e:
        if e.status != 409:
            raise

    # Create Role + RoleBinding so vext-agent SA can manage jobs/pods in this namespace
    # Wrapped in try/except — RBAC creation is best-effort here. If it fails (e.g. due to
    # kubernetes client version mismatch on V1Subject), the external RBAC applier or
    # ClusterRoleBinding will cover it.
    try:
        rbac_api = client.RbacAuthorizationV1Api()
        role = client.V1Role(
            metadata=client.V1ObjectMeta(name="vext-agent-runner", namespace=ns_name),
            rules=[
                client.V1PolicyRule(
                    api_groups=["batch"],
                    resources=["jobs"],
                    verbs=["create", "get", "list", "watch", "patch", "update", "delete"],
                ),
                client.V1PolicyRule(
                    api_groups=[""],
                    resources=["pods", "pods/log", "pods/status"],
                    verbs=["get", "list", "watch", "delete"],
                ),
                client.V1PolicyRule(
                    api_groups=[""],
                    resources=["serviceaccounts"],
                    verbs=["get", "list"],
                ),
            ],
        )
        try:
            rbac_api.create_namespaced_role(ns_name, role)
        except ApiException as e:
            if e.status != 409:
                raise

        # Use dict-based subject to avoid V1Subject version issues
        binding_body = {
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "RoleBinding",
            "metadata": {"name": "vext-agent-runner", "namespace": ns_name},
            "roleRef": {"apiGroup": "rbac.authorization.k8s.io", "kind": "Role", "name": "vext-agent-runner"},
            "subjects": [{"kind": "ServiceAccount", "name": "vext-agent", "namespace": ns_name}],
        }
        try:
            from kubernetes.utils import create_from_dict
            k8s_client = client.ApiClient()
            create_from_dict(k8s_client, binding_body, namespace=ns_name)
        except Exception:
            # Fallback: direct API call
            rbac_api.create_namespaced_role_binding(ns_name, binding_body)
        logger.info("Created vext-agent-runner Role+RoleBinding in %s", ns_name)
    except Exception as e:
        logger.warning("RBAC setup failed for %s (non-fatal): %s", ns_name, e)

    # Also bind the ClusterRole for full controller permissions (job create, pod manage, etc.)
    try:
        rbac_api = client.RbacAuthorizationV1Api()
        cr_binding = {
            "apiVersion": "rbac.authorization.k8s.io/v1",
            "kind": "RoleBinding",
            "metadata": {"name": "vext-agent-full", "namespace": ns_name},
            "roleRef": {"apiGroup": "rbac.authorization.k8s.io", "kind": "ClusterRole", "name": "vext-run-controller-agent"},
            "subjects": [{"kind": "ServiceAccount", "name": "vext-agent", "namespace": ns_name}],
        }
        try:
            rbac_api.create_namespaced_role_binding(ns_name, cr_binding)
        except ApiException as e:
            if e.status != 409:
                raise
        logger.info("Bound ClusterRole vext-run-controller-agent in %s", ns_name)
    except Exception as e:
        logger.warning("ClusterRole binding failed for %s (non-fatal): %s", ns_name, e)

    # Apply standard NetworkPolicies for agent egress control
    _apply_run_namespace_network_policies(ns_name)
    return ns_name


def delete_run_namespace(run_id: str) -> None:
    """Delete the per-run namespace, cascading all pods/jobs/policies. Idempotent.

    This is the primary cleanup path. Deleting the namespace atomically removes
    all K8s resources within it — no label-selector cleanup needed.
    """
    from kubernetes import client
    from kubernetes.client.rest import ApiException

    ns_name = f"vext-run-{run_id[:8]}"
    if not ns_name.startswith("vext-run-"):
        raise ValueError(f"Safety check failed: invalid namespace prefix for '{ns_name}'")

    _load_k8s_config()
    try:
        client.CoreV1Api().delete_namespace(
            ns_name,
            body=client.V1DeleteOptions(propagation_policy="Background"),
        )
        logger.info("Deleted namespace %s for run %s", ns_name, run_id[:8])
    except ApiException as e:
        if e.status == 404:
            logger.info("Namespace %s already deleted (404), skipping", ns_name)
        else:
            raise


def _apply_run_namespace_network_policies(ns_name: str) -> None:
    """Apply standard agent egress NetworkPolicies to a per-run namespace.

    Mirrors the policies in infra/k8s/swarm-security/network-policies.yaml but
    targets the given namespace instead of the shared vext-runs namespace.
    Uses 'vext' as the control-plane namespace selector (not 'vext-prod').
    """
    from kubernetes import client
    from kubernetes.client.rest import ApiException

    networking_api = client.NetworkingV1Api()

    policies = [
        # 1. Default deny all egress — baseline
        client.V1NetworkPolicy(
            metadata=client.V1ObjectMeta(name="default-deny-egress", namespace=ns_name),
            spec=client.V1NetworkPolicySpec(
                pod_selector=client.V1LabelSelector(),
                policy_types=["Egress"],
            ),
        ),
        # 2. Allow DNS to kube-dns
        client.V1NetworkPolicy(
            metadata=client.V1ObjectMeta(name="allow-dns", namespace=ns_name),
            spec=client.V1NetworkPolicySpec(
                pod_selector=client.V1LabelSelector(match_labels={"app": "vext-agent"}),
                policy_types=["Egress"],
                egress=[client.V1NetworkPolicyEgressRule(
                    to=[client.V1NetworkPolicyPeer(
                        namespace_selector=client.V1LabelSelector(
                            match_labels={"kubernetes.io/metadata.name": "kube-system"}
                        ),
                        pod_selector=client.V1LabelSelector(
                            match_labels={"k8s-app": "kube-dns"}
                        ),
                    )],
                    ports=[
                        client.V1NetworkPolicyPort(protocol="UDP", port=53),
                        client.V1NetworkPolicyPort(protocol="TCP", port=53),
                    ],
                )],
            ),
        ),
        # 3. Allow egress to Squid proxy (for allowlisted external targets)
        client.V1NetworkPolicy(
            metadata=client.V1ObjectMeta(name="allow-egress-proxy", namespace=ns_name),
            spec=client.V1NetworkPolicySpec(
                pod_selector=client.V1LabelSelector(match_labels={"app": "vext-agent"}),
                policy_types=["Egress"],
                egress=[client.V1NetworkPolicyEgressRule(
                    to=[client.V1NetworkPolicyPeer(
                        namespace_selector=client.V1LabelSelector(
                            match_labels={"kubernetes.io/metadata.name": "vext"}
                        ),
                        pod_selector=client.V1LabelSelector(
                            match_labels={"app": "vext-egress-proxy"}
                        ),
                    )],
                    ports=[client.V1NetworkPolicyPort(protocol="TCP", port=3128)],
                )],
            ),
        ),
        # 4. Allow egress to control plane API
        client.V1NetworkPolicy(
            metadata=client.V1ObjectMeta(name="allow-control-plane", namespace=ns_name),
            spec=client.V1NetworkPolicySpec(
                pod_selector=client.V1LabelSelector(match_labels={"app": "vext-agent"}),
                policy_types=["Egress"],
                egress=[client.V1NetworkPolicyEgressRule(
                    to=[client.V1NetworkPolicyPeer(
                        namespace_selector=client.V1LabelSelector(
                            match_labels={"kubernetes.io/metadata.name": "vext"}
                        ),
                        pod_selector=client.V1LabelSelector(
                            match_labels={"app.kubernetes.io/name": "vext-api"}
                        ),
                    )],
                    ports=[client.V1NetworkPolicyPort(protocol="TCP", port=8000)],
                )],
            ),
        ),
        # 5. Allow egress to Redis (bypass propagation, swarm directives, ETR streams)
        client.V1NetworkPolicy(
            metadata=client.V1ObjectMeta(name="allow-redis", namespace=ns_name),
            spec=client.V1NetworkPolicySpec(
                pod_selector=client.V1LabelSelector(match_labels={"app": "vext-agent"}),
                policy_types=["Egress"],
                egress=[client.V1NetworkPolicyEgressRule(
                    to=[client.V1NetworkPolicyPeer(
                        namespace_selector=client.V1LabelSelector(
                            match_labels={"kubernetes.io/metadata.name": "vext"}
                        ),
                        pod_selector=client.V1LabelSelector(
                            match_labels={"app.kubernetes.io/name": "redis"}
                        ),
                    )],
                    ports=[client.V1NetworkPolicyPort(protocol="TCP", port=6379)],
                )],
            ),
        ),
        # 6. Allow egress to artifact storage (S3 VPC endpoint / MinIO)
        client.V1NetworkPolicy(
            metadata=client.V1ObjectMeta(name="allow-artifact-storage", namespace=ns_name),
            spec=client.V1NetworkPolicySpec(
                pod_selector=client.V1LabelSelector(match_labels={"app": "vext-agent"}),
                policy_types=["Egress"],
                egress=[
                    client.V1NetworkPolicyEgressRule(
                        to=[client.V1NetworkPolicyPeer(
                            namespace_selector=client.V1LabelSelector(
                                match_labels={"kubernetes.io/metadata.name": "vext"}
                            ),
                            pod_selector=client.V1LabelSelector(
                                match_labels={"app.kubernetes.io/name": "minio"}
                            ),
                        )],
                        ports=[client.V1NetworkPolicyPort(protocol="TCP", port=9000)],
                    ),
                    # S3 VPC endpoint (10.x.x.x)
                    client.V1NetworkPolicyEgressRule(
                        to=[client.V1NetworkPolicyPeer(
                            ip_block=client.V1IPBlock(cidr="10.0.0.0/8")
                        )],
                        ports=[client.V1NetworkPolicyPort(protocol="TCP", port=443)],
                    ),
                ],
            ),
        ),
    ]

    for policy in policies:
        try:
            networking_api.create_namespaced_network_policy(ns_name, policy)
        except ApiException as e:
            if e.status != 409:
                raise
    logger.info("Applied %d NetworkPolicies to namespace %s", len(policies), ns_name)

    # v93: Copy mitmproxy addon ConfigMap from vext-runs to per-run namespace.
    # Without this, the mitmproxy sidecar crashes with "No such script" because
    # the ConfigMap is optional=True (pod starts) but mitmdump has no addon to load.
    _source_ns = os.getenv("RUNS_NAMESPACE", "vext-runs")
    try:
        src_cm = core_api.read_namespaced_config_map("vext-mitmproxy-addon", _source_ns)
        dest_cm = client.V1ConfigMap(
            metadata=client.V1ObjectMeta(name="vext-mitmproxy-addon"),
            data=src_cm.data,
        )
        try:
            core_api.create_namespaced_config_map(ns_name, dest_cm)
            logger.info("Copied vext-mitmproxy-addon ConfigMap to %s", ns_name)
        except ApiException as e:
            if e.status != 409:
                raise
    except Exception as e:
        logger.debug("Could not copy mitmproxy addon ConfigMap to %s: %s", ns_name, e)


def count_active_agent_pods(run_id: str, namespace: str = "vext-runs") -> int:
    """Count how many agent pods are still actively running for a run.

    Checks all agent types: recon-agent, strike-agent, unified-agent, sast-agent.

    Returns:
        >= 0: number of active pods
        -1: API error (caller should NOT finalize based on this)
    """
    from kubernetes import client
    from kubernetes.client.rest import ApiException

    _load_k8s_config()
    batch_api = client.BatchV1Api()

    try:
        # Search by runId only — covers all agent types (autonomous, kali, unified, operator)
        jobs = batch_api.list_namespaced_job(
            namespace, label_selector=f"vext/runId={run_id}"
        )
        active = 0
        for job in jobs.items:
            if (job.status.active or 0) > 0:
                active += 1
        return active
    except ApiException as e:
        logger.warning("Failed to list agent pods for run %s: %s", run_id, e.reason)
        return -1


def cleanup_run_pods(run_id: str, namespace: str = "vext-runs", exclude_substrings: list = None) -> None:
    """Delete all agent and operator pods/jobs for a completed run."""
    from kubernetes import client
    from kubernetes.client.rest import ApiException

    _load_k8s_config()
    batch_api = client.BatchV1Api()

    short_id = run_id[:8]
    exclude_substrings = exclude_substrings or []

    # Find all jobs for this run (supports multi-agent naming: vext-agent-{id}-{index})
    try:
        all_jobs = batch_api.list_namespaced_job(
            namespace, label_selector=f"vext/runId={run_id}"
        )
        job_names = [j.metadata.name for j in all_jobs.items]
    except Exception:
        # Fallback to known names
        job_names = [f"vext-agent-{short_id}", f"vext-operator-{short_id}"]

    for job_name in job_names:
        if any(sub in job_name for sub in exclude_substrings):
            logger.info("Keeping job %s (excluded from cleanup)", job_name)
            continue
        try:
            batch_api.delete_namespaced_job(
                job_name, namespace,
                body=client.V1DeleteOptions(propagation_policy="Background"),
            )
            logger.info("Deleted job %s for completed run %s", job_name, run_id)
        except ApiException as e:
            if e.status != 404:
                logger.warning("Failed to delete job %s: %s", job_name, e.reason)
            # 404 is fine - job already deleted
