"""Zero-Day Hunter Dispatcher — manages persistent hunting Deployment lifecycle.

Runs as a background daemon thread inside the orchestrator process (alongside
RunDispatcher). Responsibilities:
  1. Ensure the zero-day hunter K8s Deployment exists and is healthy
  2. Rotate target assignments via Redis keys
  3. Curate cross-target patterns (sync Redis → DB)
  4. Publish active run IDs so hunters can consume recon data

Unlike RunDispatcher (which creates ephemeral Jobs), this manages a persistent
Deployment that runs 24/7.
"""
import json
import logging
import os
import time
from datetime import datetime, timezone

from sqlalchemy import create_engine, text as sa_text
from sqlalchemy.orm import sessionmaker

logger = logging.getLogger(__name__)


class ZeroDayDispatcher:
    """Manages zero-day hunter Deployment lifecycle and target rotation."""

    def __init__(self):
        self.enabled = os.getenv("ZERODAY_HUNTER_ENABLED", "false").lower() in ("true", "1")
        self.namespace = os.getenv("RUNS_NAMESPACE", "vext-runs")
        self.max_hunters = int(os.getenv("ZERODAY_MAX_HUNTERS", "4"))
        self.rotation_min = int(os.getenv("ZERODAY_TARGET_ROTATION_MIN", "120"))
        self.poll_interval_sec = 30.0
        self._running = True
        self._agent_image = os.getenv("AGENT_IMAGE", "")
        self._last_rotation = 0.0
        self._last_curation = 0.0

        # Database
        db_url = os.environ.get("DATABASE_URL", "")
        if db_url:
            engine = create_engine(db_url, pool_pre_ping=True, pool_size=2)
            self._Session = sessionmaker(bind=engine)
        else:
            self._Session = None

        # Redis
        self._redis = None
        redis_url = os.getenv("REDIS_URL", "")
        if redis_url:
            try:
                import redis
                self._redis = redis.Redis.from_url(redis_url, decode_responses=False)
            except Exception as e:
                logger.warning("ZeroDayDispatcher: Redis unavailable: %s", e)

    def run_forever(self):
        """Main loop: ensure Deployment exists, rotate targets, curate patterns."""
        if not self.enabled:
            logger.info("ZeroDayDispatcher disabled (ZERODAY_HUNTER_ENABLED != true)")
            return

        logger.info(
            "ZeroDayDispatcher starting: hunters=%d, rotation=%dmin, namespace=%s",
            self.max_hunters, self.rotation_min, self.namespace,
        )

        while self._running:
            try:
                self._ensure_deployment()
            except Exception as e:
                logger.error("ZD ensure_deployment error: %s", e, exc_info=True)

            # Rotate targets every rotation_min
            now = time.monotonic()
            if now - self._last_rotation >= self.rotation_min * 60:
                try:
                    self._rotate_targets()
                except Exception as e:
                    logger.error("ZD target rotation error: %s", e, exc_info=True)
                self._last_rotation = now

            # Curate patterns every 10 min
            if now - self._last_curation >= 600:
                try:
                    self._curate_patterns()
                except Exception as e:
                    logger.error("ZD pattern curation error: %s", e, exc_info=True)
                self._last_curation = now

            # Publish active runs for hunters to consume recon data
            try:
                self._publish_active_runs()
            except Exception:
                pass

            time.sleep(self.poll_interval_sec)

    def stop(self):
        self._running = False

    def _ensure_deployment(self):
        """Create or verify the zero-day hunter K8s Deployment exists."""
        try:
            from kubernetes import client, config
            try:
                config.load_incluster_config()
            except Exception:
                config.load_kube_config()

            apps_api = client.AppsV1Api()

            deployment_name = "vext-zeroday-hunter"

            # Check if deployment exists
            try:
                dep = apps_api.read_namespaced_deployment(deployment_name, self.namespace)
                # Verify image is current
                current_image = dep.spec.template.spec.containers[0].image
                if current_image != self._agent_image and self._agent_image:
                    logger.info("Updating ZD hunter image: %s → %s", current_image, self._agent_image)
                    dep.spec.template.spec.containers[0].image = self._agent_image
                    apps_api.patch_namespaced_deployment(deployment_name, self.namespace, dep)
                # Verify replica count
                if dep.spec.replicas != self.max_hunters:
                    dep.spec.replicas = self.max_hunters
                    apps_api.patch_namespaced_deployment(deployment_name, self.namespace, dep)
                return
            except client.exceptions.ApiException as e:
                if e.status != 404:
                    raise

            # Deployment doesn't exist — create it
            logger.info("Creating ZD hunter Deployment: %d replicas", self.max_hunters)
            self._create_deployment(apps_api, client, deployment_name)

        except ImportError:
            logger.warning("kubernetes package not available — cannot manage ZD Deployment")
        except Exception as e:
            logger.error("Failed to ensure ZD Deployment: %s", e)

    def _create_deployment(self, apps_api, client, deployment_name: str):
        """Create the zero-day hunter K8s Deployment."""
        # Build env vars for hunter pods
        env_vars = {
            "VEXT_LLM_PROVIDER": "bedrock",
            "BEDROCK_MODEL_ID": "us.anthropic.claude-opus-4-6-v1",
            "BEDROCK_MAX_TOKENS": "8192",
            "HUNTER_MODE": "continuous",
            "REDIS_URL": os.getenv("REDIS_URL", ""),
            "CONTROL_PLANE_INTERNAL_URL": os.getenv("CONTROL_PLANE_INTERNAL_URL", ""),
            "INTERNAL_SERVICE_TOKEN": os.getenv("INTERNAL_SERVICE_TOKEN", ""),
            "DATABASE_URL": os.getenv("DATABASE_URL", ""),
            "ZERODAY_TARGET_ROTATION_MIN": str(self.rotation_min),
            "ZERODAY_MAX_HYPOTHESES_PER_CYCLE": os.getenv("ZERODAY_MAX_HYPOTHESES_PER_CYCLE", "20"),
            "LOG_LEVEL": "INFO",
            "SLACK_WEBHOOK_URL": os.getenv("SLACK_WEBHOOK_URL", ""),
        }

        env_list = [
            client.V1EnvVar(name=k, value=v)
            for k, v in env_vars.items() if v
        ]

        # Add IRSA token projection for Bedrock auth
        container = client.V1Container(
            name="zeroday-hunter",
            image=self._agent_image,
            command=["python", "-m", "apps.zeroday_hunter.entrypoint"],
            env=env_list,
            resources=client.V1ResourceRequirements(
                requests={"cpu": "500m", "memory": "2Gi"},
                limits={"cpu": "2", "memory": "6Gi"},
            ),
            liveness_probe=client.V1Probe(
                _exec=client.V1ExecAction(
                    command=["python", "-c",
                             "import os; exit(0 if os.path.exists('/tmp/hunter_alive') else 1)"]
                ),
                period_seconds=60,
                failure_threshold=5,
            ),
            security_context=client.V1SecurityContext(
                capabilities=client.V1Capabilities(add=["NET_ADMIN", "NET_RAW"]),
            ),
        )

        # Volume for IRSA token
        volumes = [
            client.V1Volume(
                name="aws-iam-token",
                projected=client.V1ProjectedVolumeSource(
                    sources=[
                        client.V1VolumeProjection(
                            service_account_token=client.V1ServiceAccountTokenProjection(
                                audience="sts.amazonaws.com",
                                expiration_seconds=86400,
                                path="token",
                            )
                        )
                    ]
                ),
            )
        ]

        volume_mounts = [
            client.V1VolumeMount(
                name="aws-iam-token",
                mount_path="/var/run/secrets/eks.amazonaws.com/serviceaccount",
                read_only=True,
            )
        ]
        container.volume_mounts = volume_mounts

        template = client.V1PodTemplateSpec(
            metadata=client.V1ObjectMeta(
                labels={
                    "app": "vext-zeroday-hunter",
                    "vext/component": "zeroday-hunter",
                },
            ),
            spec=client.V1PodSpec(
                service_account_name=os.getenv("ZERODAY_SERVICE_ACCOUNT", "vext-orchestrator"),
                containers=[container],
                volumes=volumes,
                restart_policy="Always",
                node_selector={"eks.amazonaws.com/nodegroup": "vext-prod-agents-expanded"},
                tolerations=[
                    client.V1Toleration(
                        key="workload", operator="Equal",
                        value="agent", effect="NoSchedule",
                    ),
                ],
            ),
        )

        deployment = client.V1Deployment(
            api_version="apps/v1",
            kind="Deployment",
            metadata=client.V1ObjectMeta(
                name=deployment_name,
                namespace=self.namespace,
                labels={"app": "vext-zeroday-hunter"},
            ),
            spec=client.V1DeploymentSpec(
                replicas=self.max_hunters,
                selector=client.V1LabelSelector(
                    match_labels={"app": "vext-zeroday-hunter"},
                ),
                template=template,
            ),
        )

        apps_api.create_namespaced_deployment(
            namespace=self.namespace,
            body=deployment,
        )
        logger.info("Created ZD hunter Deployment: %s (%d replicas)", deployment_name, self.max_hunters)

    def _rotate_targets(self):
        """Assign targets to hunter replicas via Redis."""
        if not self._Session or not self._redis:
            return

        from apps.zeroday_hunter.target_selector import select_targets_for_hunters
        db = self._Session()
        try:
            assignments = select_targets_for_hunters(
                db_session=db,
                redis_client=self._redis,
                max_hunters=self.max_hunters,
                rotation_min=self.rotation_min,
            )
            logger.info("Target rotation complete: %d/%d hunters assigned", len(assignments), self.max_hunters)
        finally:
            db.close()

    def _curate_patterns(self):
        """Sync patterns from Redis to DB for persistence."""
        if not self._Session or not self._redis:
            return

        from apps.zeroday_hunter.pattern_library import PatternLibrary
        library = PatternLibrary(self._redis)
        patterns = library.get_all_patterns(max_patterns=200)

        if not patterns:
            return

        db = self._Session()
        try:
            for p in patterns:
                db.execute(sa_text("""
                    INSERT INTO zeroday_patterns (pattern_hash, vuln_class, technology_match,
                        detection_heuristic, test_procedure, sample_payload, severity,
                        discovery_target_id, confirmation_count, false_positive_count)
                    VALUES (:hash, :vuln_class, :tech, :heuristic, :procedure,
                            :payload, :severity, :target_id, :confirms, :fps)
                    ON CONFLICT (pattern_hash)
                    DO UPDATE SET
                        confirmation_count = GREATEST(zeroday_patterns.confirmation_count, :confirms),
                        false_positive_count = GREATEST(zeroday_patterns.false_positive_count, :fps),
                        updated_at = NOW()
                """), {
                    "hash": p.pattern_hash,
                    "vuln_class": p.vuln_class,
                    "tech": p.technology_match,
                    "heuristic": p.detection_heuristic,
                    "procedure": p.test_procedure,
                    "payload": p.sample_payload,
                    "severity": p.severity,
                    "target_id": p.discovery_target_id,
                    "confirms": p.confirmation_count,
                    "fps": p.false_positive_count,
                })
            db.commit()
            logger.debug("Curated %d patterns from Redis → DB", len(patterns))
        except Exception as e:
            logger.warning("Pattern curation failed: %s", e)
            try:
                db.rollback()
            except Exception:
                pass
        finally:
            db.close()

    def _publish_active_runs(self):
        """Publish active run IDs so hunters can consume their recon data."""
        if not self._Session or not self._redis:
            return

        db = self._Session()
        try:
            rows = db.execute(sa_text("""
                SELECT id, project_id FROM runs
                WHERE status IN ('RUNNING', 'QUEUED')
                ORDER BY created_at DESC LIMIT 20
            """)).fetchall()

            pipe = self._redis.pipeline()
            pipe.delete("zd:active_runs")
            for row in rows:
                pipe.sadd("zd:active_runs", str(row[0]))
                if row[1]:
                    pipe.set(f"zd:run_project:{row[0]}", str(row[1]), ex=7200)
            pipe.expire("zd:active_runs", 120)  # Refresh every 2 min
            pipe.execute()
        except Exception:
            pass
        finally:
            db.close()
