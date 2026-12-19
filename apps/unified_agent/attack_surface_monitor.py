"""
VEXT Attack Surface Monitor (ASM)
==================================

Background sweep module that monitors target attack surfaces for changes:
  - Certificate Transparency logs (crt.sh)
  - DNS changes (dnsx diffs)
  - Technology stack drift (httpx fingerprint diffs)
  - Port changes (naabu scan diffs)

Runs as a CronJob every 2 hours (infra/k8s/asm-monitor-cronjob.yaml).
Uses Redis hashes for last-known-state caching and reports changes to the
control plane API via the internal endpoint.

Design:
  - Each sweep method returns a list of AssetChange dataclasses.
  - Redis keys: asm:{project_id}:{sweep_type} — stores JSON of last state.
  - All HTTP calls use httpx with timeouts and graceful degradation.
  - No ORM imports — raw HTTP to the control plane only.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CONTROL_PLANE_API_URL = os.environ.get(
    "CONTROL_PLANE_API_URL",
    "http://vext-api.vext.svc.cluster.local:8000",
)
INTERNAL_SERVICE_TOKEN = os.environ.get("INTERNAL_SERVICE_TOKEN", "")
REDIS_URL = os.environ.get("REDIS_URL", "redis://vext-redis.vext.svc.cluster.local:6379/0")

CRT_SH_URL = "https://crt.sh"
CRT_SH_TIMEOUT = 30
SWEEP_TIMEOUT = 120  # seconds per sweep method

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class AssetChange:
    """A single detected change in the attack surface."""
    type: str           # ct_cert, dns_new_subdomain, dns_ip_change, tech_change, port_change
    domain: str
    old_value: Optional[str] = None
    new_value: Optional[str] = None
    detected_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Redis state helper
# ---------------------------------------------------------------------------


class _RedisState:
    """Thin wrapper around Redis for last-known-state caching."""

    def __init__(self) -> None:
        self._client = None

    def _connect(self) -> None:
        if self._client is not None:
            return
        try:
            import redis
            self._client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
            self._client.ping()
        except Exception as exc:
            logger.warning("Redis connection failed (%s), running stateless", exc)
            self._client = None

    def get_state(self, project_id: str, sweep_type: str) -> Optional[Dict[str, Any]]:
        self._connect()
        if self._client is None:
            return None
        try:
            raw = self._client.get(f"asm:{project_id}:{sweep_type}")
            return json.loads(raw) if raw else None
        except Exception:
            return None

    def set_state(self, project_id: str, sweep_type: str, state: Dict[str, Any]) -> None:
        self._connect()
        if self._client is None:
            return
        try:
            self._client.set(
                f"asm:{project_id}:{sweep_type}",
                json.dumps(state, default=str),
                ex=86400 * 7,  # 7-day TTL
            )
        except Exception as exc:
            logger.warning("Redis set_state failed: %s", exc)


# ---------------------------------------------------------------------------
# Attack Surface Monitor
# ---------------------------------------------------------------------------


class AttackSurfaceMonitor:
    """Monitors a project's attack surface for changes across multiple dimensions."""

    def __init__(self, project_id: str, domains: List[str]) -> None:
        self.project_id = project_id
        self.domains = domains
        self._redis = _RedisState()
        self._http = httpx.AsyncClient(timeout=30, follow_redirects=True)

    async def close(self) -> None:
        await self._http.aclose()

    # ------------------------------------------------------------------
    # Public — run all sweeps
    # ------------------------------------------------------------------

    async def run_sweep(self) -> List[AssetChange]:
        """Execute all sweep methods and return aggregated changes."""
        logger.info(
            "[ASM] Starting sweep for project %s (%d domains)",
            self.project_id,
            len(self.domains),
        )
        t0 = time.monotonic()
        all_changes: List[AssetChange] = []

        sweep_methods = [
            self.sweep_ct_logs,
            self.sweep_dns,
            self.sweep_tech_stack,
            self.sweep_ports,
        ]

        results = await asyncio.gather(
            *[self._run_with_timeout(m) for m in sweep_methods],
            return_exceptions=True,
        )

        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error("[ASM] Sweep %d failed: %s", i, result)
                continue
            all_changes.extend(result)

        elapsed = time.monotonic() - t0
        logger.info(
            "[ASM] Sweep complete for project %s: %d changes in %.1fs",
            self.project_id,
            len(all_changes),
            elapsed,
        )

        if all_changes:
            await self._report_changes(all_changes)

        return all_changes

    async def _run_with_timeout(self, coro_fn) -> List[AssetChange]:
        try:
            return await asyncio.wait_for(coro_fn(), timeout=SWEEP_TIMEOUT)
        except asyncio.TimeoutError:
            logger.warning("[ASM] Sweep timed out: %s", coro_fn.__name__)
            return []

    # ------------------------------------------------------------------
    # Certificate Transparency
    # ------------------------------------------------------------------

    async def sweep_ct_logs(self) -> List[AssetChange]:
        """Query crt.sh for new certificates matching target domains."""
        changes: List[AssetChange] = []
        prev_state = self._redis.get_state(self.project_id, "ct") or {}
        new_state: Dict[str, List[str]] = {}

        for domain in self.domains:
            try:
                resp = await self._http.get(
                    f"{CRT_SH_URL}/",
                    params={"q": f"%.{domain}", "output": "json"},
                    timeout=CRT_SH_TIMEOUT,
                )
                if resp.status_code == 429:
                    logger.warning("[ASM-CT] Rate limited on crt.sh for %s", domain)
                    await asyncio.sleep(5)
                    continue
                if resp.status_code != 200:
                    logger.warning("[ASM-CT] crt.sh returned %d for %s", resp.status_code, domain)
                    continue

                certs = resp.json()
                current_ids = sorted(set(str(c.get("id", "")) for c in certs))
                new_state[domain] = current_ids

                prev_ids = set(prev_state.get(domain, []))
                new_ids = set(current_ids) - prev_ids

                for cert in certs:
                    if str(cert.get("id", "")) in new_ids:
                        common_name = cert.get("common_name", "")
                        issuer = cert.get("issuer_name", "")
                        changes.append(AssetChange(
                            type="ct_cert",
                            domain=common_name or domain,
                            old_value=None,
                            new_value=f"cert_id={cert.get('id')} issuer={issuer}",
                            metadata={
                                "cert_id": cert.get("id"),
                                "common_name": common_name,
                                "issuer": issuer,
                                "not_before": cert.get("not_before"),
                                "not_after": cert.get("not_after"),
                                "name_value": cert.get("name_value"),
                            },
                        ))
            except httpx.TimeoutException:
                logger.warning("[ASM-CT] Timeout querying crt.sh for %s", domain)
            except Exception as exc:
                logger.error("[ASM-CT] Error for %s: %s", domain, exc)

        self._redis.set_state(self.project_id, "ct", new_state)
        logger.info("[ASM-CT] Found %d new certificates", len(changes))
        return changes

    # ------------------------------------------------------------------
    # DNS changes
    # ------------------------------------------------------------------

    async def sweep_dns(self) -> List[AssetChange]:
        """Compare current dnsx results against last known state."""
        changes: List[AssetChange] = []
        prev_state = self._redis.get_state(self.project_id, "dns") or {}
        new_state: Dict[str, Dict[str, str]] = {}

        for domain in self.domains:
            try:
                result = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda d=domain: subprocess.run(
                        ["dnsx", "-silent", "-a", "-resp", "-d", d],
                        capture_output=True, text=True, timeout=60,
                    ),
                )
                current_records: Dict[str, str] = {}
                for line in result.stdout.strip().split("\n"):
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    subdomain = parts[0] if parts else ""
                    ip = parts[-1].strip("[]") if len(parts) > 1 else ""
                    if subdomain:
                        current_records[subdomain] = ip

                new_state[domain] = current_records
                prev_records = prev_state.get(domain, {})

                # Detect new subdomains
                for sub, ip in current_records.items():
                    if sub not in prev_records:
                        changes.append(AssetChange(
                            type="dns_new_subdomain",
                            domain=sub,
                            old_value=None,
                            new_value=ip,
                            metadata={"parent_domain": domain},
                        ))
                    elif prev_records.get(sub) != ip:
                        changes.append(AssetChange(
                            type="dns_ip_change",
                            domain=sub,
                            old_value=prev_records[sub],
                            new_value=ip,
                            metadata={"parent_domain": domain},
                        ))

            except subprocess.TimeoutExpired:
                logger.warning("[ASM-DNS] dnsx timeout for %s", domain)
            except FileNotFoundError:
                logger.warning("[ASM-DNS] dnsx not found, skipping DNS sweep")
                break
            except Exception as exc:
                logger.error("[ASM-DNS] Error for %s: %s", domain, exc)

        self._redis.set_state(self.project_id, "dns", new_state)
        logger.info("[ASM-DNS] Found %d DNS changes", len(changes))
        return changes

    # ------------------------------------------------------------------
    # Technology stack changes
    # ------------------------------------------------------------------

    async def sweep_tech_stack(self) -> List[AssetChange]:
        """Compare httpx fingerprints between sweeps to detect tech changes."""
        changes: List[AssetChange] = []
        prev_state = self._redis.get_state(self.project_id, "tech") or {}
        new_state: Dict[str, Dict[str, Any]] = {}

        for domain in self.domains:
            try:
                result = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda d=domain: subprocess.run(
                        [
                            "httpx", "-silent", "-json",
                            "-tech-detect", "-status-code", "-title",
                            "-u", d,
                        ],
                        capture_output=True, text=True, timeout=60,
                    ),
                )

                for line in result.stdout.strip().split("\n"):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    url = entry.get("url", domain)
                    tech_list = sorted(entry.get("tech", []))
                    status_code = entry.get("status_code")
                    title = entry.get("title", "")

                    fingerprint = {
                        "tech": tech_list,
                        "status_code": status_code,
                        "title": title,
                    }
                    new_state[url] = fingerprint

                    prev_fp = prev_state.get(url, {})
                    prev_tech = set(prev_fp.get("tech", []))
                    curr_tech = set(tech_list)
                    new_tech = curr_tech - prev_tech

                    if new_tech:
                        changes.append(AssetChange(
                            type="tech_change",
                            domain=url,
                            old_value=json.dumps(sorted(prev_tech)) if prev_tech else None,
                            new_value=json.dumps(sorted(new_tech)),
                            metadata={
                                "full_stack": tech_list,
                                "status_code": status_code,
                                "title": title,
                            },
                        ))

            except subprocess.TimeoutExpired:
                logger.warning("[ASM-TECH] httpx timeout for %s", domain)
            except FileNotFoundError:
                logger.warning("[ASM-TECH] httpx not found, skipping tech sweep")
                break
            except Exception as exc:
                logger.error("[ASM-TECH] Error for %s: %s", domain, exc)

        self._redis.set_state(self.project_id, "tech", new_state)
        logger.info("[ASM-TECH] Found %d tech stack changes", len(changes))
        return changes

    # ------------------------------------------------------------------
    # Port changes
    # ------------------------------------------------------------------

    async def sweep_ports(self) -> List[AssetChange]:
        """Compare naabu scans between sweeps to detect new open ports."""
        changes: List[AssetChange] = []
        prev_state = self._redis.get_state(self.project_id, "ports") or {}
        new_state: Dict[str, List[int]] = {}

        for domain in self.domains:
            try:
                result = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda d=domain: subprocess.run(
                        ["naabu", "-host", d, "-silent", "-top-ports", "1000"],
                        capture_output=True, text=True, timeout=90,
                    ),
                )

                current_ports: Set[int] = set()
                for line in result.stdout.strip().split("\n"):
                    line = line.strip()
                    if not line:
                        continue
                    # naabu outputs host:port
                    parts = line.rsplit(":", 1)
                    if len(parts) == 2:
                        try:
                            current_ports.add(int(parts[1]))
                        except ValueError:
                            pass

                sorted_ports = sorted(current_ports)
                new_state[domain] = sorted_ports

                prev_ports = set(prev_state.get(domain, []))
                new_ports = current_ports - prev_ports
                closed_ports = prev_ports - current_ports

                for port in new_ports:
                    changes.append(AssetChange(
                        type="port_change",
                        domain=domain,
                        old_value=None,
                        new_value=str(port),
                        metadata={"change": "opened", "port": port},
                    ))

                for port in closed_ports:
                    changes.append(AssetChange(
                        type="port_change",
                        domain=domain,
                        old_value=str(port),
                        new_value=None,
                        metadata={"change": "closed", "port": port},
                    ))

            except subprocess.TimeoutExpired:
                logger.warning("[ASM-PORTS] naabu timeout for %s", domain)
            except FileNotFoundError:
                logger.warning("[ASM-PORTS] naabu not found, skipping port sweep")
                break
            except Exception as exc:
                logger.error("[ASM-PORTS] Error for %s: %s", domain, exc)

        self._redis.set_state(self.project_id, "ports", new_state)
        logger.info("[ASM-PORTS] Found %d port changes", len(changes))
        return changes

    # ------------------------------------------------------------------
    # Report changes to control plane
    # ------------------------------------------------------------------

    async def _report_changes(self, changes: List[AssetChange]) -> None:
        """POST changes to the internal ASM endpoint."""
        url = (
            f"{CONTROL_PLANE_API_URL}/api/v1/internal/projects/"
            f"{self.project_id}/asset-changes"
        )
        headers = {"X-Internal-Token": INTERNAL_SERVICE_TOKEN}
        payload = [asdict(c) for c in changes]

        try:
            resp = await self._http.post(url, json=payload, headers=headers, timeout=15)
            if resp.status_code < 300:
                logger.info("[ASM] Reported %d changes to control plane", len(changes))
            else:
                logger.warning(
                    "[ASM] Control plane returned %d: %s",
                    resp.status_code,
                    resp.text[:200],
                )
        except Exception as exc:
            logger.error("[ASM] Failed to report changes: %s", exc)


# ---------------------------------------------------------------------------
# CronJob entrypoint
# ---------------------------------------------------------------------------


async def _main() -> None:
    """Fetch active projects and run ASM sweep for each."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        stream=sys.stdout,
    )
    logger.info("[ASM] Attack Surface Monitor starting")

    headers = {"X-Internal-Token": INTERNAL_SERVICE_TOKEN}
    async with httpx.AsyncClient(timeout=15) as client:
        try:
            resp = await client.get(
                f"{CONTROL_PLANE_API_URL}/api/v1/internal/projects",
                headers=headers,
            )
            resp.raise_for_status()
            projects = resp.json()
        except Exception as exc:
            logger.error("[ASM] Failed to fetch projects: %s", exc)
            sys.exit(1)

    total_changes = 0
    for project in projects:
        project_id = project.get("id", "")
        domains = project.get("domains", [])
        if not domains:
            logger.debug("[ASM] Skipping project %s: no domains", project_id)
            continue

        monitor = AttackSurfaceMonitor(project_id=project_id, domains=domains)
        try:
            changes = await monitor.run_sweep()
            total_changes += len(changes)
        except Exception as exc:
            logger.error("[ASM] Sweep failed for project %s: %s", project_id, exc)
        finally:
            await monitor.close()

    logger.info("[ASM] All sweeps complete. Total changes: %d", total_changes)


if __name__ == "__main__":
    asyncio.run(_main())
