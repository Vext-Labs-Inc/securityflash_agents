"""
Continuous Monitor — Persistent attack surface monitoring for VEXT projects.

Runs periodic lightweight recon sweeps against configured targets, performs
differential analysis against the last known snapshot, and auto-spawns
targeted hypothesis workers when attack surface changes are detected (new
endpoints, changed technologies, new subdomains).

Integrates with:
- differential_analyzer.py: AttackSurfaceSnapshot / SurfaceDelta comparison
- intelligence_store.py: AttackSurface model for recon results
- rate_limiter.py: Per-domain rate limit enforcement
- k8s_jobs.py: Hypothesis worker pod spawning

Feature flag: VEXT_CONTINUOUS_MONITORING_ENABLED (default false).
Per-project enable/disable via project config stored in client_memory.
"""
import asyncio
import json
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse

import httpx

from .differential_analyzer import (
    AttackSurfaceSnapshot,
    SurfaceDelta,
    compute_delta,
    deserialize_snapshot,
    load_previous_snapshot,
    save_current_snapshot,
    serialize_snapshot,
)

logger = logging.getLogger(__name__)

# ── Feature Flag ─────────────────────────────────────────────────────────────

CONTINUOUS_MONITORING_ENABLED = os.getenv(
    "VEXT_CONTINUOUS_MONITORING_ENABLED", "false"
).lower() in ("true", "1", "yes")

# ── Constants ────────────────────────────────────────────────────────────────

_DEFAULT_INTERVAL_HOURS = 24
_MAX_CONCURRENT_SWEEPS = 3
_SWEEP_TIMEOUT_SEC = 600  # 10 minutes per sweep
_HYPOTHESIS_BATCH_SIZE = 10
_N8N_WEBHOOK_TIMEOUT_SEC = 15

# Redis keys
_MONITOR_STATE_PREFIX = "continuous_monitor:state:"
_MONITOR_LOCK_PREFIX = "continuous_monitor:lock:"
_LOCK_TTL_SEC = _SWEEP_TIMEOUT_SEC + 60  # sweep timeout + buffer

# client_memory key for per-project monitoring config
MONITOR_CONFIG_MEMORY_KEY = "CONTINUOUS_MONITOR_CONFIG"


# ── Data Structures ──────────────────────────────────────────────────────────


@dataclass
class MonitoringConfig:
    """Configuration for continuous monitoring of a single project.

    Attributes:
        project_id: UUID of the project to monitor.
        target_url: Primary target URL for recon sweeps.
        interval_hours: Hours between sweep cycles (default 24).
        enabled: Whether monitoring is active for this project.
        rate_limit_profile: Rate limiter profile name (e.g. "passive", "stealth").
        notification_webhook: Optional N8N webhook URL for change alerts.
    """

    project_id: str
    target_url: str
    interval_hours: float = _DEFAULT_INTERVAL_HOURS
    enabled: bool = True
    rate_limit_profile: str = "passive"
    notification_webhook: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MonitoringConfig":
        """Reconstruct from a dictionary."""
        return cls(
            project_id=data["project_id"],
            target_url=data["target_url"],
            interval_hours=data.get("interval_hours", _DEFAULT_INTERVAL_HOURS),
            enabled=data.get("enabled", True),
            rate_limit_profile=data.get("rate_limit_profile", "passive"),
            notification_webhook=data.get("notification_webhook"),
        )


@dataclass
class MonitoringAlert:
    """An alert generated when a significant surface change is detected.

    Attributes:
        alert_type: Category of change detected.
        severity: Alert severity level (info, low, medium, high).
        message: Human-readable summary of the change.
        details: Structured data about the change for downstream consumers.
    """

    alert_type: str  # new_subdomain, new_endpoint, tech_change, surface_expansion
    severity: str  # info, low, medium, high
    message: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return asdict(self)


@dataclass
class MonitoringSweepResult:
    """Result of a single monitoring sweep cycle.

    Attributes:
        project_id: The project that was swept.
        timestamp: ISO-8601 timestamp of the sweep.
        surface_snapshot: The newly captured attack surface snapshot.
        delta: Computed delta against previous snapshot, if a baseline exists.
        new_hypotheses: Hypothesis worker specs generated from the delta.
        alerts: Alerts generated for significant changes.
    """

    project_id: str
    timestamp: str
    surface_snapshot: AttackSurfaceSnapshot
    delta: Optional[SurfaceDelta] = None
    new_hypotheses: List[Dict[str, Any]] = field(default_factory=list)
    alerts: List[MonitoringAlert] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "project_id": self.project_id,
            "timestamp": self.timestamp,
            "surface_snapshot": self.surface_snapshot.to_dict(),
            "delta": self.delta.to_dict() if self.delta else None,
            "new_hypotheses": self.new_hypotheses,
            "alerts": [a.to_dict() for a in self.alerts],
        }


# ── Core Monitor ─────────────────────────────────────────────────────────────


class ContinuousMonitor:
    """Persistent monitoring loop that detects attack surface changes.

    Runs periodic lightweight recon sweeps, computes diffs against the last
    known snapshot, generates alerts, and spawns hypothesis workers for
    newly discovered attack surface.

    Args:
        db: SQLAlchemy Session for snapshot persistence.
        redis_client: Redis client for state tracking and distributed locking.
    """

    def __init__(self, db: Any, redis_client: Any):
        self._db = db
        self._redis = redis_client
        self._active_tasks: Dict[str, asyncio.Task] = {}
        self._semaphore = asyncio.Semaphore(_MAX_CONCURRENT_SWEEPS)
        self._shutdown_event = asyncio.Event()

    # ── Public API ───────────────────────────────────────────────────────

    async def start_monitoring(self, config: MonitoringConfig) -> None:
        """Start a persistent monitoring loop for a project.

        If monitoring is already active for this project, the existing loop
        is cancelled and replaced with the new configuration.

        Args:
            config: Monitoring configuration for the project.
        """
        if not CONTINUOUS_MONITORING_ENABLED:
            logger.warning(
                "Continuous monitoring disabled globally. Set "
                "VEXT_CONTINUOUS_MONITORING_ENABLED=true to enable."
            )
            return

        if not config.enabled:
            logger.info(
                "Monitoring disabled for project %s — skipping",
                config.project_id,
            )
            return

        # Cancel any existing loop for this project
        await self.stop_monitoring(config.project_id)

        task = asyncio.create_task(
            self._monitoring_loop(config),
            name=f"monitor-{config.project_id[:8]}",
        )
        self._active_tasks[config.project_id] = task

        # Persist config to client_memory
        self._save_monitor_config(config)

        logger.info(
            "Started continuous monitoring for project %s (target=%s, interval=%sh)",
            config.project_id,
            config.target_url,
            config.interval_hours,
        )

    async def stop_monitoring(self, project_id: str) -> None:
        """Stop the monitoring loop for a project.

        Args:
            project_id: UUID of the project to stop monitoring.
        """
        task = self._active_tasks.pop(project_id, None)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            logger.info("Stopped monitoring for project %s", project_id)

        # Update Redis state
        self._set_state(project_id, "stopped")

    async def shutdown(self) -> None:
        """Gracefully shut down all monitoring loops."""
        self._shutdown_event.set()
        project_ids = list(self._active_tasks.keys())
        for project_id in project_ids:
            await self.stop_monitoring(project_id)
        logger.info("Continuous monitor shut down — %d loops stopped", len(project_ids))

    async def run_sweep(self, config: MonitoringConfig) -> MonitoringSweepResult:
        """Execute a single monitoring sweep for a project.

        This is the main sweep logic, usable both from the persistent loop
        and as a one-shot invocation.

        Steps:
            1. Acquire distributed lock to prevent concurrent sweeps.
            2. Run lightweight recon against the target.
            3. Load previous snapshot and compute delta.
            4. Generate alerts for significant changes.
            5. Generate hypothesis worker specs for new surface.
            6. Persist the new snapshot.

        Args:
            config: Monitoring configuration for the project.

        Returns:
            The sweep result with snapshot, delta, hypotheses, and alerts.
        """
        project_id = config.project_id
        timestamp = datetime.now(timezone.utc).isoformat()

        # Acquire distributed lock
        lock_key = f"{_MONITOR_LOCK_PREFIX}{project_id}"
        lock_acquired = self._acquire_lock(lock_key)
        if not lock_acquired:
            logger.warning(
                "Could not acquire sweep lock for project %s — another sweep "
                "may be in progress",
                project_id,
            )
            return MonitoringSweepResult(
                project_id=project_id,
                timestamp=timestamp,
                surface_snapshot=AttackSurfaceSnapshot(timestamp=timestamp),
                alerts=[
                    MonitoringAlert(
                        alert_type="sweep_skipped",
                        severity="info",
                        message="Sweep skipped — lock held by another instance",
                    )
                ],
            )

        try:
            self._set_state(project_id, "sweeping")

            # Step 1: Lightweight recon sweep
            logger.info("Starting recon sweep for project %s", project_id)
            current_snapshot = await self._recon_sweep(config.target_url)
            current_snapshot.timestamp = timestamp

            # Step 2: Load previous snapshot and compute delta
            previous_snapshot = load_previous_snapshot(self._db, project_id)
            delta: Optional[SurfaceDelta] = None
            if previous_snapshot:
                delta = compute_delta(previous_snapshot, current_snapshot)
                logger.info(
                    "Differential analysis for project %s: has_changes=%s",
                    project_id,
                    delta.has_changes if delta else False,
                )

            # Step 3: Generate alerts
            alerts = self._generate_alerts(delta) if delta else []

            # Step 4: Generate hypothesis workers for new surface
            hypotheses: List[Dict[str, Any]] = []
            if delta and delta.has_changes:
                hypotheses = await self._generate_hypotheses(delta)

            # Step 5: Persist the new snapshot
            save_current_snapshot(self._db, project_id, current_snapshot)

            # Step 6: Send alerts via webhook
            if alerts:
                await self._send_alerts(alerts, config)

            result = MonitoringSweepResult(
                project_id=project_id,
                timestamp=timestamp,
                surface_snapshot=current_snapshot,
                delta=delta,
                new_hypotheses=hypotheses,
                alerts=alerts,
            )

            self._set_state(project_id, "idle")

            logger.info(
                "Sweep complete for project %s: %d endpoints, %d alerts, "
                "%d hypotheses",
                project_id,
                len(current_snapshot.endpoints),
                len(alerts),
                len(hypotheses),
            )

            return result

        except Exception:
            logger.exception("Sweep failed for project %s", project_id)
            self._set_state(project_id, "error")
            raise

        finally:
            self._release_lock(lock_key)

    # ── Recon Sweep ──────────────────────────────────────────────────────

    async def _recon_sweep(self, target_url: str) -> AttackSurfaceSnapshot:
        """Run a lightweight recon sweep against the target.

        Performs subdomain enumeration, HTTP probing, and technology
        fingerprinting without launching heavy tools. This is intentionally
        lighter than a full pentest recon phase.

        Args:
            target_url: The primary target URL to sweep.

        Returns:
            A fresh AttackSurfaceSnapshot of the current surface.
        """
        snapshot = AttackSurfaceSnapshot()
        parsed = urlparse(target_url)
        base_domain = parsed.hostname or ""

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(_SWEEP_TIMEOUT_SEC),
            follow_redirects=True,
            verify=False,
        ) as client:
            # 1. HTTP probe — check target is alive and collect headers
            await self._probe_target(client, target_url, snapshot)

            # 2. Subdomain enumeration via crt.sh (passive, no tools)
            await self._enumerate_subdomains_passive(client, base_domain, snapshot)

            # 3. Technology fingerprinting from response headers
            await self._fingerprint_technologies(client, target_url, snapshot)

            # 4. Crawl for endpoint discovery (lightweight — robots.txt, sitemap)
            await self._discover_endpoints(client, target_url, snapshot)

        return snapshot

    async def _probe_target(
        self,
        client: httpx.AsyncClient,
        target_url: str,
        snapshot: AttackSurfaceSnapshot,
    ) -> None:
        """HTTP probe the target and collect basic response data."""
        try:
            resp = await client.get(target_url)
            snapshot.endpoints.add(f"GET /")

            # Extract technologies from headers
            server = resp.headers.get("server", "")
            if server:
                snapshot.technologies[server] = ""

            powered_by = resp.headers.get("x-powered-by", "")
            if powered_by:
                snapshot.technologies[powered_by] = ""

            logger.debug(
                "Probe %s: status=%d, server=%s",
                target_url,
                resp.status_code,
                server,
            )
        except httpx.HTTPError as exc:
            logger.warning("Probe failed for %s: %s", target_url, exc)

    async def _enumerate_subdomains_passive(
        self,
        client: httpx.AsyncClient,
        base_domain: str,
        snapshot: AttackSurfaceSnapshot,
    ) -> None:
        """Passive subdomain enumeration via crt.sh certificate transparency."""
        if not base_domain:
            return

        crtsh_url = f"https://crt.sh/?q=%.{base_domain}&output=json"
        try:
            resp = await client.get(crtsh_url, timeout=30.0)
            if resp.status_code == 200:
                entries = resp.json()
                seen: Set[str] = set()
                for entry in entries:
                    name_value = entry.get("name_value", "")
                    for name in name_value.split("\n"):
                        name = name.strip().lower()
                        if name and name.endswith(base_domain) and name not in seen:
                            seen.add(name)
                            snapshot.subdomains.add(name)
                logger.debug(
                    "crt.sh enumeration for %s: %d subdomains",
                    base_domain,
                    len(seen),
                )
        except (httpx.HTTPError, json.JSONDecodeError) as exc:
            logger.warning("crt.sh enumeration failed for %s: %s", base_domain, exc)

    async def _fingerprint_technologies(
        self,
        client: httpx.AsyncClient,
        target_url: str,
        snapshot: AttackSurfaceSnapshot,
    ) -> None:
        """Lightweight technology fingerprinting from HTTP responses."""
        # Check common technology indicator paths
        tech_probes = {
            "/wp-login.php": "WordPress",
            "/wp-json/wp/v2/": "WordPress REST API",
            "/.well-known/openid-configuration": "OpenID Connect",
            "/api/swagger.json": "Swagger",
            "/graphql": "GraphQL",
            "/health": "Health Check",
            "/actuator/info": "Spring Boot Actuator",
            "/.env": "Exposed dotenv",
        }

        for path, tech_name in tech_probes.items():
            try:
                resp = await client.head(
                    f"{target_url.rstrip('/')}{path}",
                    timeout=10.0,
                )
                if resp.status_code < 404:
                    snapshot.technologies[tech_name] = ""
                    snapshot.endpoints.add(f"GET {path}")
            except httpx.HTTPError:
                pass

    async def _discover_endpoints(
        self,
        client: httpx.AsyncClient,
        target_url: str,
        snapshot: AttackSurfaceSnapshot,
    ) -> None:
        """Discover endpoints from robots.txt and sitemap.xml."""
        base = target_url.rstrip("/")

        # robots.txt
        try:
            resp = await client.get(f"{base}/robots.txt", timeout=10.0)
            if resp.status_code == 200:
                for line in resp.text.splitlines():
                    line = line.strip()
                    if line.lower().startswith(("allow:", "disallow:")):
                        path = line.split(":", 1)[1].strip()
                        if path and path != "/":
                            snapshot.endpoints.add(f"GET {path}")
        except httpx.HTTPError:
            pass

        # sitemap.xml
        try:
            resp = await client.get(f"{base}/sitemap.xml", timeout=10.0)
            if resp.status_code == 200 and "<url>" in resp.text:
                # Simple extraction without XML parser
                for segment in resp.text.split("<loc>"):
                    if "</loc>" in segment:
                        url = segment.split("</loc>")[0].strip()
                        parsed = urlparse(url)
                        if parsed.path and parsed.path != "/":
                            snapshot.endpoints.add(f"GET {parsed.path}")
        except httpx.HTTPError:
            pass

    # ── Alert Generation ─────────────────────────────────────────────────

    def _generate_alerts(self, delta: SurfaceDelta) -> List[MonitoringAlert]:
        """Generate alerts from a surface delta.

        Severity mapping:
        - new_subdomain: medium (potential new attack surface)
        - new_endpoint: low (incremental change)
        - tech_change: medium (may introduce CVEs)
        - surface_expansion: high (significant growth in attack surface)

        Args:
            delta: The computed surface delta.

        Returns:
            List of alerts, possibly empty if no significant changes.
        """
        if not delta.has_changes:
            return []

        alerts: List[MonitoringAlert] = []

        # New subdomains
        for subdomain in sorted(delta.new_subdomains):
            alerts.append(
                MonitoringAlert(
                    alert_type="new_subdomain",
                    severity="medium",
                    message=f"New subdomain discovered: {subdomain}",
                    details={"subdomain": subdomain},
                )
            )

        # New endpoints — group into a single alert if many
        if delta.new_endpoints:
            count = len(delta.new_endpoints)
            sample = sorted(delta.new_endpoints)[:5]
            alerts.append(
                MonitoringAlert(
                    alert_type="new_endpoint",
                    severity="low" if count < 10 else "medium",
                    message=f"{count} new endpoint(s) discovered",
                    details={
                        "count": count,
                        "sample": sample,
                        "endpoints": sorted(delta.new_endpoints),
                    },
                )
            )

        # Technology changes
        for tech, old_ver, new_ver in delta.changed_technologies:
            alerts.append(
                MonitoringAlert(
                    alert_type="tech_change",
                    severity="medium",
                    message=f"Technology change: {tech} {old_ver or '(new)'} -> {new_ver or '(unknown)'}",
                    details={
                        "technology": tech,
                        "old_version": old_ver,
                        "new_version": new_ver,
                    },
                )
            )

        # Surface expansion — high severity if substantial growth
        total_new = (
            len(delta.new_endpoints)
            + len(delta.new_subdomains)
            + sum(len(v) for v in delta.new_parameters.values())
        )
        if total_new > 20:
            alerts.append(
                MonitoringAlert(
                    alert_type="surface_expansion",
                    severity="high",
                    message=(
                        f"Significant attack surface expansion: {total_new} new items "
                        f"({len(delta.new_endpoints)} endpoints, "
                        f"{len(delta.new_subdomains)} subdomains, "
                        f"{sum(len(v) for v in delta.new_parameters.values())} parameters)"
                    ),
                    details={
                        "total_new_items": total_new,
                        "new_endpoints": len(delta.new_endpoints),
                        "new_subdomains": len(delta.new_subdomains),
                        "new_parameters": sum(
                            len(v) for v in delta.new_parameters.values()
                        ),
                    },
                )
            )

        return alerts

    # ── Hypothesis Generation ────────────────────────────────────────────

    async def _generate_hypotheses(
        self, delta: SurfaceDelta
    ) -> List[Dict[str, Any]]:
        """Generate hypothesis worker specs from a surface delta.

        Each hypothesis is a lightweight worker spec that can be dispatched
        as a targeted agent task to probe the newly discovered surface.

        Args:
            delta: The computed surface delta.

        Returns:
            List of hypothesis worker specification dicts.
        """
        hypotheses: List[Dict[str, Any]] = []

        # Hypothesis for new endpoints — test for common vulns
        for endpoint in sorted(delta.new_endpoints)[:_HYPOTHESIS_BATCH_SIZE]:
            method, _, path = endpoint.partition(" ")
            hypotheses.append(
                {
                    "type": "new_endpoint_probe",
                    "target_endpoint": endpoint,
                    "method": method,
                    "path": path,
                    "priority": "medium",
                    "tests": [
                        "auth_bypass",
                        "idor",
                        "injection_fuzzing",
                        "method_tampering",
                    ],
                    "source": "continuous_monitor",
                }
            )

        # Hypothesis for technology changes — CVE checks
        for tech, old_ver, new_ver in delta.changed_technologies:
            hypotheses.append(
                {
                    "type": "tech_change_cve_check",
                    "technology": tech,
                    "old_version": old_ver,
                    "new_version": new_ver,
                    "priority": "high",
                    "tests": ["cve_lookup", "version_specific_exploits"],
                    "source": "continuous_monitor",
                }
            )

        # Hypothesis for new subdomains — full recon + probe
        for subdomain in sorted(delta.new_subdomains)[:_HYPOTHESIS_BATCH_SIZE]:
            hypotheses.append(
                {
                    "type": "new_subdomain_recon",
                    "subdomain": subdomain,
                    "priority": "high",
                    "tests": [
                        "port_scan",
                        "tech_fingerprint",
                        "default_creds",
                        "subdomain_takeover",
                    ],
                    "source": "continuous_monitor",
                }
            )

        # Hypothesis for new parameters — injection testing
        param_count = 0
        for endpoint, params in sorted(delta.new_parameters.items()):
            if param_count >= _HYPOTHESIS_BATCH_SIZE:
                break
            hypotheses.append(
                {
                    "type": "new_parameter_injection",
                    "target_endpoint": endpoint,
                    "parameters": sorted(params),
                    "priority": "medium",
                    "tests": ["sqli", "xss", "ssrf", "command_injection"],
                    "source": "continuous_monitor",
                }
            )
            param_count += 1

        logger.info(
            "Generated %d hypotheses from surface delta",
            len(hypotheses),
        )
        return hypotheses

    # ── Alert Delivery ───────────────────────────────────────────────────

    async def _send_alerts(
        self, alerts: List[MonitoringAlert], config: MonitoringConfig
    ) -> None:
        """Send alerts via N8N webhook and log them.

        Args:
            alerts: List of alerts to deliver.
            config: Monitoring configuration (contains webhook URL).
        """
        for alert in alerts:
            logger.info(
                "MONITOR ALERT [%s/%s] project=%s: %s",
                alert.alert_type,
                alert.severity,
                config.project_id,
                alert.message,
            )

        # Persist alerts to Redis for dashboard consumption
        if self._redis:
            try:
                alerts_key = f"continuous_monitor:alerts:{config.project_id}"
                payload = json.dumps(
                    [a.to_dict() for a in alerts],
                    separators=(",", ":"),
                )
                self._redis.setex(alerts_key, 86400 * 7, payload)  # 7-day TTL
            except Exception:
                logger.exception("Failed to persist alerts to Redis")

        # N8N webhook delivery
        if not config.notification_webhook:
            return

        webhook_payload = {
            "project_id": config.project_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "alert_count": len(alerts),
            "alerts": [a.to_dict() for a in alerts],
            "target_url": config.target_url,
        }

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(_N8N_WEBHOOK_TIMEOUT_SEC)
            ) as client:
                resp = await client.post(
                    config.notification_webhook,
                    json=webhook_payload,
                )
                if resp.status_code < 300:
                    logger.info(
                        "Alerts delivered to N8N webhook for project %s (%d alerts)",
                        config.project_id,
                        len(alerts),
                    )
                else:
                    logger.warning(
                        "N8N webhook returned %d for project %s",
                        resp.status_code,
                        config.project_id,
                    )
        except httpx.HTTPError as exc:
            logger.warning(
                "N8N webhook delivery failed for project %s: %s",
                config.project_id,
                exc,
            )

    # ── Monitoring Loop ──────────────────────────────────────────────────

    async def _monitoring_loop(self, config: MonitoringConfig) -> None:
        """Persistent loop that runs sweeps at the configured interval.

        Handles graceful shutdown via the shutdown event and respects the
        concurrency semaphore to limit parallel sweeps.

        Args:
            config: Monitoring configuration for the project.
        """
        interval_sec = config.interval_hours * 3600
        project_id = config.project_id

        logger.info(
            "Monitoring loop started for project %s (interval=%ss)",
            project_id,
            interval_sec,
        )

        while not self._shutdown_event.is_set():
            try:
                async with self._semaphore:
                    result = await asyncio.wait_for(
                        self.run_sweep(config),
                        timeout=_SWEEP_TIMEOUT_SEC,
                    )

                    # Dispatch hypothesis workers if any were generated
                    if result.new_hypotheses:
                        await self._dispatch_hypothesis_workers(
                            config, result.new_hypotheses
                        )

            except asyncio.TimeoutError:
                logger.error(
                    "Sweep timed out for project %s after %ds",
                    project_id,
                    _SWEEP_TIMEOUT_SEC,
                )
                self._set_state(project_id, "timeout")
            except asyncio.CancelledError:
                logger.info("Monitoring loop cancelled for project %s", project_id)
                raise
            except Exception:
                logger.exception(
                    "Unexpected error in monitoring loop for project %s",
                    project_id,
                )
                self._set_state(project_id, "error")

            # Wait for the next interval or shutdown
            try:
                await asyncio.wait_for(
                    self._shutdown_event.wait(),
                    timeout=interval_sec,
                )
                # If we get here, shutdown was requested
                break
            except asyncio.TimeoutError:
                # Normal — interval elapsed, run next sweep
                pass

    async def _dispatch_hypothesis_workers(
        self,
        config: MonitoringConfig,
        hypotheses: List[Dict[str, Any]],
    ) -> None:
        """Dispatch hypothesis worker pods for new surface discoveries.

        Creates targeted agent tasks via the internal API so the orchestrator
        can schedule them as part of its normal dispatch loop.

        Args:
            config: Monitoring configuration.
            hypotheses: List of hypothesis worker specs to dispatch.
        """
        api_base = os.getenv(
            "VEXT_API_URL",
            "http://vext-api.vext.svc.cluster.local:8000",
        )
        internal_token = os.getenv("INTERNAL_SERVICE_TOKEN", "")

        if not internal_token:
            logger.warning(
                "No INTERNAL_SERVICE_TOKEN — cannot dispatch hypothesis workers"
            )
            return

        dispatched = 0
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(30.0),
            headers={
                "X-Internal-Token": internal_token,
                "Content-Type": "application/json",
            },
        ) as client:
            for hypothesis in hypotheses:
                try:
                    payload = {
                        "project_id": config.project_id,
                        "task_type": "HYPOTHESIS_PROBE",
                        "input_params": hypothesis,
                        "priority": hypothesis.get("priority", "medium"),
                        "source": "continuous_monitor",
                    }
                    resp = await client.post(
                        f"{api_base}/api/v1/internal/tasks",
                        json=payload,
                    )
                    if resp.status_code < 300:
                        dispatched += 1
                    else:
                        logger.warning(
                            "Failed to dispatch hypothesis worker: %d %s",
                            resp.status_code,
                            resp.text[:200],
                        )
                except httpx.HTTPError as exc:
                    logger.warning("Hypothesis dispatch failed: %s", exc)

        logger.info(
            "Dispatched %d/%d hypothesis workers for project %s",
            dispatched,
            len(hypotheses),
            config.project_id,
        )

    # ── State Management (Redis) ─────────────────────────────────────────

    def _set_state(self, project_id: str, state: str) -> None:
        """Update monitoring state in Redis.

        Args:
            project_id: Project UUID.
            state: Current state (idle, sweeping, stopped, error, timeout).
        """
        if not self._redis:
            return
        try:
            key = f"{_MONITOR_STATE_PREFIX}{project_id}"
            self._redis.hset(
                key,
                mapping={
                    "state": state,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            self._redis.expire(key, 86400 * 30)  # 30-day TTL
        except Exception:
            logger.debug("Failed to update monitor state in Redis", exc_info=True)

    def _acquire_lock(self, lock_key: str) -> bool:
        """Acquire a distributed lock via Redis SET NX.

        Args:
            lock_key: The Redis key for the lock.

        Returns:
            True if lock was acquired, False otherwise.
        """
        if not self._redis:
            return True  # No Redis → single-instance, always proceed
        try:
            return bool(
                self._redis.set(lock_key, "1", nx=True, ex=_LOCK_TTL_SEC)
            )
        except Exception:
            logger.debug("Failed to acquire lock %s", lock_key, exc_info=True)
            return True  # Fail open — better to sweep than skip

    def _release_lock(self, lock_key: str) -> None:
        """Release a distributed lock.

        Args:
            lock_key: The Redis key for the lock.
        """
        if not self._redis:
            return
        try:
            self._redis.delete(lock_key)
        except Exception:
            logger.debug("Failed to release lock %s", lock_key, exc_info=True)

    # ── Config Persistence ───────────────────────────────────────────────

    def _save_monitor_config(self, config: MonitoringConfig) -> None:
        """Persist monitoring config to client_memory for restart recovery.

        Args:
            config: The monitoring configuration to persist.
        """
        try:
            from sqlalchemy import text as sa_text

            serialized = json.dumps(config.to_dict(), separators=(",", ":"))
            self._db.execute(
                sa_text(
                    "INSERT INTO client_memory (customer_id, key, value, updated_at) "
                    "VALUES (:cid, :key, :val, NOW()) "
                    "ON CONFLICT (customer_id, key) "
                    "DO UPDATE SET value = :val, updated_at = NOW()"
                ),
                {
                    "cid": config.project_id,
                    "key": MONITOR_CONFIG_MEMORY_KEY,
                    "val": serialized,
                },
            )
            self._db.commit()
        except Exception:
            logger.exception(
                "Failed to save monitor config for project %s",
                config.project_id,
            )
            try:
                self._db.rollback()
            except Exception:
                pass

    def load_all_configs(self) -> List[MonitoringConfig]:
        """Load all active monitoring configs from client_memory.

        Used on startup to resume monitoring for previously configured projects.

        Returns:
            List of active monitoring configurations.
        """
        try:
            from sqlalchemy import text as sa_text

            rows = self._db.execute(
                sa_text(
                    "SELECT customer_id, value FROM client_memory "
                    "WHERE key = :key"
                ),
                {"key": MONITOR_CONFIG_MEMORY_KEY},
            ).fetchall()

            configs: List[MonitoringConfig] = []
            for row in rows:
                try:
                    data = json.loads(row[1])
                    config = MonitoringConfig.from_dict(data)
                    if config.enabled:
                        configs.append(config)
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    logger.warning(
                        "Invalid monitor config for customer %s: %s",
                        row[0],
                        exc,
                    )

            logger.info(
                "Loaded %d active monitoring configs from client_memory",
                len(configs),
            )
            return configs

        except Exception:
            logger.exception("Failed to load monitoring configs")
            return []
