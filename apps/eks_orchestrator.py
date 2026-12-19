"""
EKS Orchestrator - Polls VEXT API and creates K8s Jobs

This is the critical piece that connects the API (control plane) to EKS (execution plane).
It runs as a Deployment in the EKS cluster and:
1. Long-polls POST /api/v1/orchestrator/next for queued runs
2. When a task is received, creates a K8s Job to execute the run
3. Reports job status back via POST /api/v1/orchestrator/report

Environment Variables:
    CONTROL_PLANE_API_URL: VEXT API URL (e.g., http://vext-api.vext.svc.cluster.local:8000)
    INTERNAL_SERVICE_TOKEN: Shared secret for authenticated API calls
    AGENT_IMAGE: ECR image for agent pods (e.g., xxx.dkr.ecr.us-east-1.amazonaws.com/vext/agent:latest)
    DEFAULT_NAMESPACE: Default K8s namespace if not specified (default: vext-runs)
    POLL_TIMEOUT_SECONDS: Long-poll timeout (default: 25)
    ERROR_BACKOFF_SECONDS: Sleep time after error (default: 5)
"""
import os
import sys
import time
import logging
import signal
import requests
from datetime import datetime, timezone
from typing import Optional, Dict, Any

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("eks_orchestrator")

# Configuration from environment
CONTROL_PLANE_URL = os.getenv("CONTROL_PLANE_API_URL", "").rstrip("/")
INTERNAL_TOKEN = os.getenv("INTERNAL_SERVICE_TOKEN", "")
AGENT_IMAGE = os.getenv("AGENT_IMAGE", "securityflash-agents:latest")
DEFAULT_NAMESPACE = os.getenv("DEFAULT_NAMESPACE", "securityflash")
POLL_TIMEOUT_SECONDS = int(os.getenv("POLL_TIMEOUT_SECONDS", "25"))
ERROR_BACKOFF_SECONDS = int(os.getenv("ERROR_BACKOFF_SECONDS", "5"))

# Running flag for graceful shutdown
running = True


def handle_shutdown(signum, frame):
    """Handle shutdown signals gracefully."""
    global running
    logger.info(f"Received signal {signum}, shutting down...")
    running = False


def validate_config():
    """Validate required configuration is present."""
    if not CONTROL_PLANE_URL:
        logger.error("CONTROL_PLANE_API_URL environment variable is required")
        sys.exit(1)
    if not INTERNAL_TOKEN:
        logger.error("INTERNAL_SERVICE_TOKEN environment variable is required")
        sys.exit(1)
    if not AGENT_IMAGE:
        logger.error("AGENT_IMAGE environment variable is required")
        sys.exit(1)

    logger.info(f"Configuration validated:")
    logger.info(f"  CONTROL_PLANE_URL: {CONTROL_PLANE_URL}")
    logger.info(f"  AGENT_IMAGE: {AGENT_IMAGE}")
    logger.info(f"  DEFAULT_NAMESPACE: {DEFAULT_NAMESPACE}")
    logger.info(f"  POLL_TIMEOUT_SECONDS: {POLL_TIMEOUT_SECONDS}")


def poll_for_task() -> Optional[Dict[str, Any]]:
    """
    Long-poll the VEXT API for the next runnable task.

    Returns:
        Task specification dict if available, None if no tasks.

    Raises:
        requests.RequestException: If API call fails
    """
    url = f"{CONTROL_PLANE_URL}/api/v1/orchestrator/next"
    headers = {
        "X-Internal-Token": INTERNAL_TOKEN,
        "Content-Type": "application/json"
    }
    params = {"timeout": POLL_TIMEOUT_SECONDS}

    logger.debug(f"Polling for task: {url}")

    response = requests.post(
        url,
        headers=headers,
        params=params,
        timeout=POLL_TIMEOUT_SECONDS + 10  # HTTP timeout slightly longer than poll timeout
    )

    if response.status_code == 204:
        # No content - no tasks available
        logger.debug("No tasks available (204)")
        return None

    response.raise_for_status()

    task = response.json()
    logger.info(
        f"TASK_RECEIVED run_id={task.get('run_id')} "
        f"program_id={task.get('program_id')} "
        f"namespace={task.get('namespace')}"
    )
    return task


def create_k8s_job(task: Dict[str, Any]) -> str:
    """
    Create a Kubernetes Job from the task specification.

    Args:
        task: Task specification from the orchestrator/next endpoint

    Returns:
        Job name

    Raises:
        kubernetes.client.rest.ApiException: If job creation fails
    """
    from kubernetes import client, config
    from kubernetes.client.rest import ApiException

    run_id = task["run_id"]
    program_id = task["program_id"]
    namespace = task.get("namespace", DEFAULT_NAMESPACE)
    image_tag = task.get("image_tag", AGENT_IMAGE)
    env_vars = task.get("env_vars", {})
    resource_limits = task.get("resource_limits", {})

    # Job name format: sf-run-{first 8 chars of run_id}
    job_name = f"sf-run-{run_id[:8]}"

    logger.info(f"Creating K8s Job: name={job_name} namespace={namespace} image={image_tag}")

    # Ensure namespace exists
    try:
        core_api = client.CoreV1Api()
        try:
            core_api.read_namespace(namespace)
        except ApiException as e:
            if e.status == 404:
                logger.info(f"Creating namespace: {namespace}")
                ns_body = client.V1Namespace(
                    metadata=client.V1ObjectMeta(
                        name=namespace,
                        labels={
                            "app": "securityflash",
                            "program-id": program_id
                        }
                    )
                )
                core_api.create_namespace(ns_body)
            else:
                raise
    except ApiException as e:
        logger.error(f"Failed to ensure namespace {namespace}: {e}")
        raise

    # Build environment variables list
    env_list = [
        client.V1EnvVar(name=k, value=str(v))
        for k, v in env_vars.items()
    ]

    # Add required env vars if not present
    required_envs = {
        "RUN_ID": run_id,
        "PROGRAM_ID": program_id,
        "CONTROL_PLANE_INTERNAL_URL": CONTROL_PLANE_URL,
        "INTERNAL_SERVICE_TOKEN": INTERNAL_TOKEN
    }
    for key, value in required_envs.items():
        if key not in env_vars:
            env_list.append(client.V1EnvVar(name=key, value=value))

    # Resource limits
    resources = None
    if resource_limits:
        resources = client.V1ResourceRequirements(
            limits={
                "cpu": resource_limits.get("cpu", "2"),
                "memory": resource_limits.get("memory", "4Gi")
            },
            requests={
                "cpu": resource_limits.get("cpu_request", "500m"),
                "memory": resource_limits.get("memory_request", "1Gi")
            }
        )
    else:
        # Default resource limits
        resources = client.V1ResourceRequirements(
            limits={"cpu": "2", "memory": "4Gi"},
            requests={"cpu": "500m", "memory": "1Gi"}
        )

    # Build Job spec
    job = client.V1Job(
        api_version="batch/v1",
        kind="Job",
        metadata=client.V1ObjectMeta(
            name=job_name,
            namespace=namespace,
            labels={
                "app": "securityflash",
                "component": "agent",
                "run-id": run_id,
                "program-id": program_id
            }
        ),
        spec=client.V1JobSpec(
            # Cleanup job 1 hour after completion
            ttl_seconds_after_finished=3600,
            # Don't retry on failure
            backoff_limit=0,
            # Allow running for up to 4 hours
            active_deadline_seconds=14400,
            template=client.V1PodTemplateSpec(
                metadata=client.V1ObjectMeta(
                    labels={
                        "app": "securityflash",
                        "component": "agent",
                        "run-id": run_id,
                        "program-id": program_id
                    }
                ),
                spec=client.V1PodSpec(
                    containers=[
                        client.V1Container(
                            name="agent",
                            image=image_tag,
                            command=["python", "-m", "apps.k8s_job_entrypoint"],
                            env=env_list,
                            resources=resources,
                            # Security context for tool execution
                            security_context=client.V1SecurityContext(
                                run_as_non_root=False,  # Some tools need root
                                privileged=False,
                                allow_privilege_escalation=False
                            ),
                            # Volume mounts for workspace
                            volume_mounts=[
                                client.V1VolumeMount(
                                    name="workspace",
                                    mount_path="/work"
                                )
                            ]
                        )
                    ],
                    # Don't restart on failure - let Job handle it
                    restart_policy="Never",
                    # Use emptyDir for workspace
                    volumes=[
                        client.V1Volume(
                            name="workspace",
                            empty_dir=client.V1EmptyDirVolumeSource(
                                size_limit="10Gi"
                            )
                        )
                    ],
                    # Schedule with some affinity for security tools
                    tolerations=[
                        client.V1Toleration(
                            key="security-tools",
                            operator="Equal",
                            value="true",
                            effect="NoSchedule"
                        )
                    ]
                )
            )
        )
    )

    # Create the Job
    batch_api = client.BatchV1Api()
    try:
        created_job = batch_api.create_namespaced_job(namespace=namespace, body=job)
        logger.info(f"JOB_CREATED name={job_name} namespace={namespace} uid={created_job.metadata.uid}")
        return job_name
    except ApiException as e:
        if e.status == 409:
            # Job already exists - this could happen on retry
            logger.warning(f"Job {job_name} already exists in namespace {namespace}")
            return job_name
        raise


def report_status(
    run_id: str,
    status: str,
    job_name: Optional[str] = None,
    namespace: Optional[str] = None,
    error: Optional[str] = None
):
    """
    Report task processing status back to the VEXT API.

    Args:
        run_id: Run ID
        status: Status string ('accepted', 'rejected', 'failed')
        job_name: K8s Job name if created
        namespace: K8s namespace if created
        error: Error message if status is 'rejected' or 'failed'
    """
    url = f"{CONTROL_PLANE_URL}/api/v1/orchestrator/report"
    headers = {
        "X-Internal-Token": INTERNAL_TOKEN,
        "Content-Type": "application/json"
    }
    payload = {
        "run_id": run_id,
        "status": status,
        "job_name": job_name,
        "namespace": namespace,
        "error": error
    }

    logger.info(f"REPORT_STATUS run_id={run_id} status={status} job_name={job_name}")

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        logger.debug(f"Status reported successfully for run {run_id}")
    except requests.RequestException as e:
        logger.error(f"Failed to report status for run {run_id}: {e}")
        # Don't raise - job was created, just failed to report


def main():
    """Main orchestrator loop."""
    global running

    # Setup signal handlers
    signal.signal(signal.SIGTERM, handle_shutdown)
    signal.signal(signal.SIGINT, handle_shutdown)

    # Validate configuration
    validate_config()

    # Load Kubernetes config
    try:
        from kubernetes import config
        # Try in-cluster config first (running inside K8s)
        try:
            config.load_incluster_config()
            logger.info("Loaded in-cluster Kubernetes config")
        except config.config_exception.ConfigException:
            # Fall back to kubeconfig (local development)
            config.load_kube_config()
            logger.info("Loaded kubeconfig from file")
    except Exception as e:
        logger.error(f"Failed to load Kubernetes config: {e}")
        sys.exit(1)

    logger.info("=" * 80)
    logger.info("SecurityFlash EKS Orchestrator starting")
    logger.info("=" * 80)

    consecutive_errors = 0
    max_consecutive_errors = 10

    while running:
        try:
            # Poll for next task
            task = poll_for_task()

            if task:
                run_id = task.get("run_id")
                namespace = task.get("namespace", DEFAULT_NAMESPACE)

                try:
                    # Create K8s Job
                    job_name = create_k8s_job(task)

                    # Report success
                    report_status(
                        run_id=run_id,
                        status="accepted",
                        job_name=job_name,
                        namespace=namespace
                    )

                    logger.info(f"TASK_COMPLETED run_id={run_id} job_name={job_name}")

                except Exception as e:
                    logger.error(f"Failed to create job for run {run_id}: {e}", exc_info=True)
                    report_status(
                        run_id=run_id,
                        status="failed",
                        namespace=namespace,
                        error=str(e)
                    )

            # Reset error count on success
            consecutive_errors = 0

        except requests.RequestException as e:
            consecutive_errors += 1
            logger.error(f"API error (attempt {consecutive_errors}/{max_consecutive_errors}): {e}")

            if consecutive_errors >= max_consecutive_errors:
                logger.error("Too many consecutive errors, exiting")
                sys.exit(1)

            # Backoff on error
            time.sleep(ERROR_BACKOFF_SECONDS * consecutive_errors)

        except Exception as e:
            consecutive_errors += 1
            logger.error(f"Unexpected error (attempt {consecutive_errors}/{max_consecutive_errors}): {e}", exc_info=True)

            if consecutive_errors >= max_consecutive_errors:
                logger.error("Too many consecutive errors, exiting")
                sys.exit(1)

            time.sleep(ERROR_BACKOFF_SECONDS * consecutive_errors)

    logger.info("EKS Orchestrator shutting down gracefully")


if __name__ == "__main__":
    main()
