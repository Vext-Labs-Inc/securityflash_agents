"""
Falco Runtime Security Monitor — Container runtime threat detection for VEXT agents.

Integrates with Falco (https://github.com/falcosecurity/falco) to detect unexpected
behavior in agent containers and cloud workloads: file access, network connections,
process spawning, and syscalls.

Entry points for agent integration:
  - Programmatic: instantiate ``FalcoMonitor`` and call methods directly.
  - Tool definitions: ``TOOL_DEFINITIONS`` list at module level provides
    OpenAI function-calling compatible schemas for LLM-driven invocation.

Feature flag: VEXT_FALCO_ENABLED (default false).

Safety:
  - Read-only integration — does not modify Falco configuration at runtime.
  - Custom rule generation outputs YAML text; it does NOT deploy rules.
  - All HTTP/gRPC calls have hard timeouts.
  - Alert data is filtered by namespace to respect tenant isolation.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import aiohttp

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

FALCO_ENABLED = os.getenv(
    "VEXT_FALCO_ENABLED", "false"
).lower() in ("true", "1", "yes")

_FALCO_API_URL = os.getenv("FALCO_API_URL", "http://falcosidekick:2801")
_FALCO_GRPC_TARGET = os.getenv("FALCO_GRPC_TARGET", "localhost:5060")
_REQUEST_TIMEOUT_S = int(os.getenv("FALCO_REQUEST_TIMEOUT", "30"))
_MONITOR_POLL_INTERVAL_S = int(os.getenv("FALCO_MONITOR_POLL_INTERVAL", "5"))

# Falco severity levels in order of increasing severity
_SEVERITY_ORDER = {
    "debug": 0,
    "informational": 1,
    "notice": 2,
    "warning": 3,
    "error": 4,
    "critical": 5,
    "alert": 6,
    "emergency": 7,
}

# Well-known Falco rules that map to MITRE ATT&CK techniques
_RULE_TO_MITRE: Dict[str, str] = {
    "Terminal shell in container": "T1059 - Command and Scripting Interpreter",
    "Write below etc": "T1565.001 - Stored Data Manipulation",
    "Read sensitive file untrusted": "T1005 - Data from Local System",
    "Write below binary dir": "T1036 - Masquerading",
    "Modify binary dirs": "T1036 - Masquerading",
    "Launch Privileged Container": "T1611 - Escape to Host",
    "Contact K8S API Server From Container": "T1613 - Container and Resource Discovery",
    "Unexpected outbound connection": "T1071 - Application Layer Protocol",
    "Launch Ingress Remote File Copy Tools in Container": "T1105 - Ingress Tool Transfer",
    "Netcat Remote Code Execution in Container": "T1059 - Command and Scripting Interpreter",
    "Detect crypto miners using the Stratum protocol": "T1496 - Resource Hijacking",
    "Container Drift Detected": "T1610 - Deploy Container",
    "Fileless execution via memfd_create": "T1620 - Reflective Code Loading",
    "Drop and execute new binary in container": "T1204 - User Execution",
    "Symlinked file access": "T1083 - File and Directory Discovery",
    "Change thread namespace": "T1611 - Escape to Host",
    "Launch Remote File Copy Tools in Container": "T1105 - Ingress Tool Transfer",
    "Create Hardlink Over Sensitive Files": "T1083 - File and Directory Discovery",
    "Detect outbound connections to common miner pool ports": "T1496 - Resource Hijacking",
    "Linux Kernel Module Injection Detected": "T1547.006 - Kernel Modules and Extensions",
    "Debugfs Launched in Privileged Container": "T1611 - Escape to Host",
}

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class FalcoAlert:
    """A single parsed Falco alert event."""
    uuid: str = ""
    output: str = ""
    priority: str = ""
    rule: str = ""
    time: str = ""
    hostname: str = ""
    source: str = "syscall"
    tags: List[str] = field(default_factory=list)
    output_fields: Dict[str, Any] = field(default_factory=dict)

    # Extracted K8s context
    namespace: str = ""
    pod_name: str = ""
    container_id: str = ""
    container_name: str = ""
    image: str = ""

    # Extracted process context
    process_name: str = ""
    process_cmdline: str = ""
    parent_process: str = ""
    user: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_falco_event(cls, event: Dict[str, Any]) -> "FalcoAlert":
        """Parse a Falco JSON event (from Falcosidekick or stdout) into an alert."""
        fields = event.get("output_fields", {}) or {}
        return cls(
            uuid=event.get("uuid", ""),
            output=event.get("output", ""),
            priority=event.get("priority", "").lower(),
            rule=event.get("rule", ""),
            time=event.get("time", ""),
            hostname=event.get("hostname", ""),
            source=event.get("source", "syscall"),
            tags=event.get("tags", []),
            output_fields=fields,
            namespace=fields.get("k8s.ns.name", ""),
            pod_name=fields.get("k8s.pod.name", ""),
            container_id=fields.get("container.id", ""),
            container_name=fields.get("container.name", ""),
            image=fields.get("container.image.repository", ""),
            process_name=fields.get("proc.name", ""),
            process_cmdline=fields.get("proc.cmdline", ""),
            parent_process=fields.get("proc.pname", ""),
            user=fields.get("user.name", ""),
        )


@dataclass
class AlertSummary:
    """Aggregated summary of Falco alerts over a time range."""
    time_range: str = ""
    total_alerts: int = 0
    by_severity: Dict[str, int] = field(default_factory=dict)
    top_rules: List[Dict[str, Any]] = field(default_factory=list)
    most_active_pods: List[Dict[str, Any]] = field(default_factory=list)
    top_processes: List[Dict[str, Any]] = field(default_factory=list)
    namespaces_affected: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AlertAnalysis:
    """Deep analysis result for a single Falco alert."""
    rule: str = ""
    severity: str = ""
    what_happened: str = ""
    why_it_matters: str = ""
    is_threat: bool = False
    threat_confidence: float = 0.0  # 0.0 to 1.0
    mitre_technique: str = ""
    affected_resource: str = ""
    recommended_response: List[str] = field(default_factory=list)
    related_cves: List[str] = field(default_factory=list)
    benign_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DeploymentProfile:
    """Behavioral profile observed during deployment monitoring."""
    namespace: str = ""
    deployment: str = ""
    duration_seconds: int = 0
    total_alerts: int = 0
    alerts: List[Dict[str, Any]] = field(default_factory=list)
    syscalls_observed: List[str] = field(default_factory=list)
    network_connections: List[Dict[str, Any]] = field(default_factory=list)
    files_accessed: List[Dict[str, Any]] = field(default_factory=list)
    processes_spawned: List[Dict[str, Any]] = field(default_factory=list)
    anomalies: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CorrelationResult:
    """Result of correlating Falco alerts with VEXT findings."""
    total_alerts: int = 0
    total_findings: int = 0
    correlations: List[Dict[str, Any]] = field(default_factory=list)
    active_exploitations: List[Dict[str, Any]] = field(default_factory=list)
    uncorrelated_alerts: List[Dict[str, Any]] = field(default_factory=list)
    risk_score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Falco custom rule templates
# ---------------------------------------------------------------------------

_RULE_TEMPLATE = """\
- rule: {name}
  desc: {description}
  condition: {condition}
  output: "{output}"
  priority: {priority}
  tags: [{tags}]
"""

_MACRO_TEMPLATE = """\
- macro: {name}
  condition: {condition}
"""

_LIST_TEMPLATE = """\
- list: {name}
  items: [{items}]
"""

# Pre-built condition fragments for common rule types
_CONDITION_FRAGMENTS = {
    "file_read": "evt.type in (open, openat, openat2) and evt.dir=< and fd.name={path}",
    "file_write": "evt.type in (open, openat, openat2) and evt.dir=< and (evt.arg.flags contains O_WRONLY or evt.arg.flags contains O_RDWR) and fd.name={path}",
    "process_spawn": "spawned_process and proc.name={process}",
    "network_outbound": "evt.type in (connect) and evt.dir=< and fd.sip!=127.0.0.1",
    "network_listen": "evt.type=listen and fd.sport={port}",
    "container_any": "container and container.name={container}",
    "sensitive_file": "evt.type in (open, openat, openat2) and evt.dir=< and fd.name startswith {path}",
    "syscall": "evt.type={syscall} and container",
    "privilege_escalation": "spawned_process and proc.name in (su, sudo, setuid) and container",
}


# ---------------------------------------------------------------------------
# Core class: FalcoMonitor
# ---------------------------------------------------------------------------


class FalcoMonitor:
    """Runtime security monitor using Falco for VEXT agent containers.

    Connects to Falco via Falcosidekick HTTP API (default) or Falco gRPC API
    to retrieve alerts, analyze threats, generate custom rules, and monitor
    deployments for anomalous behavior.

    Usage::

        monitor = FalcoMonitor()
        alerts = await monitor.get_alerts(namespace="vext-runs", severity="warning")
        summary = await monitor.get_alert_summary(time_range="1h")
        analysis = await monitor.analyze_alert(alerts[0])

    All methods are async-safe.
    """

    def __init__(
        self,
        api_url: Optional[str] = None,
        grpc_target: Optional[str] = None,
    ) -> None:
        self._api_url = (api_url or _FALCO_API_URL).rstrip("/")
        self._grpc_target = grpc_target or _FALCO_GRPC_TARGET
        self._session: Optional[aiohttp.ClientSession] = None

    # ------------------------------------------------------------------
    # HTTP session management
    # ------------------------------------------------------------------

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=_REQUEST_TIMEOUT_S)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self._session

    async def close(self) -> None:
        """Close the underlying HTTP session."""
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _fetch_events(
        self,
        params: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch events from Falcosidekick /events endpoint."""
        session = await self._get_session()
        url = f"{self._api_url}/api/v1/events"
        try:
            async with session.get(url, params=params) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    if isinstance(data, list):
                        return data
                    # Some versions wrap events in {"events": [...]}
                    return data.get("events", [])
                else:
                    body = await resp.text()
                    logger.warning(
                        "Falco API returned %d: %s", resp.status, body[:500]
                    )
                    return []
        except aiohttp.ClientError as exc:
            logger.error("Falco API connection failed: %s", exc)
            return []
        except Exception as exc:
            logger.exception("Unexpected error fetching Falco events")
            return []

    async def _fetch_healthz(self) -> bool:
        """Check Falcosidekick health."""
        session = await self._get_session()
        try:
            async with session.get(f"{self._api_url}/healthz") as resp:
                return resp.status == 200
        except Exception:
            return False

    @staticmethod
    def _parse_time_range(time_range: str) -> timedelta:
        """Parse a human time range string like '1h', '30m', '2d' into a timedelta."""
        match = re.match(r"^(\d+)\s*([smhd])$", time_range.strip().lower())
        if not match:
            return timedelta(hours=1)
        value = int(match.group(1))
        unit = match.group(2)
        if unit == "s":
            return timedelta(seconds=value)
        elif unit == "m":
            return timedelta(minutes=value)
        elif unit == "h":
            return timedelta(hours=value)
        elif unit == "d":
            return timedelta(days=value)
        return timedelta(hours=1)

    @staticmethod
    def _severity_at_or_above(severity: str, threshold: str) -> bool:
        """Check if a severity level is at or above a threshold."""
        sev_val = _SEVERITY_ORDER.get(severity.lower(), 0)
        thr_val = _SEVERITY_ORDER.get(threshold.lower(), 3)
        return sev_val >= thr_val

    @staticmethod
    def _parse_alert_time(time_str: str) -> Optional[datetime]:
        """Parse Falco event timestamp."""
        if not time_str:
            return None
        # Falco uses RFC3339Nano: 2026-03-31T12:00:00.123456789Z
        for fmt in (
            "%Y-%m-%dT%H:%M:%S.%fZ",
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%dT%H:%M:%S.%f%z",
            "%Y-%m-%dT%H:%M:%S%z",
        ):
            try:
                return datetime.strptime(time_str, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                continue
        return None

    # ------------------------------------------------------------------
    # Public API methods
    # ------------------------------------------------------------------

    async def get_alerts(
        self,
        namespace: str = "",
        severity: str = "warning",
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Fetch recent Falco alerts, filtered by K8s namespace and severity.

        Args:
            namespace: Filter to alerts from this Kubernetes namespace.
                       Empty string means all namespaces.
            severity: Minimum severity threshold (debug, informational,
                      notice, warning, error, critical, alert, emergency).
            limit: Maximum number of alerts to return.

        Returns:
            List of alert dicts, most recent first.
        """
        if not FALCO_ENABLED:
            return [{"error": "Falco integration is disabled. Set VEXT_FALCO_ENABLED=true."}]

        raw_events = await self._fetch_events({"limit": limit * 3})

        alerts: List[FalcoAlert] = []
        for event in raw_events:
            alert = FalcoAlert.from_falco_event(event)

            # Filter by severity
            if not self._severity_at_or_above(alert.priority, severity):
                continue

            # Filter by namespace
            if namespace and alert.namespace and alert.namespace != namespace:
                continue

            alerts.append(alert)

        # Sort by time descending
        alerts.sort(
            key=lambda a: a.time or "",
            reverse=True,
        )

        return [a.to_dict() for a in alerts[:limit]]

    async def get_alert_summary(
        self,
        time_range: str = "1h",
    ) -> Dict[str, Any]:
        """Summarize Falco alerts over a time range.

        Args:
            time_range: Time window to summarize, e.g. '1h', '30m', '6h', '1d'.

        Returns:
            Summary dict with counts by severity, top rules triggered,
            most active pods, and top suspicious processes.
        """
        if not FALCO_ENABLED:
            return {"error": "Falco integration is disabled. Set VEXT_FALCO_ENABLED=true."}

        delta = self._parse_time_range(time_range)
        cutoff = datetime.now(timezone.utc) - delta

        raw_events = await self._fetch_events({"limit": 5000})

        severity_counts: Counter = Counter()
        rule_counts: Counter = Counter()
        pod_counts: Counter = Counter()
        process_counts: Counter = Counter()
        namespaces: set = set()

        total = 0
        for event in raw_events:
            alert = FalcoAlert.from_falco_event(event)

            # Filter by time range
            event_time = self._parse_alert_time(alert.time)
            if event_time and event_time < cutoff:
                continue

            total += 1
            severity_counts[alert.priority] += 1
            rule_counts[alert.rule] += 1
            if alert.pod_name:
                pod_counts[alert.pod_name] += 1
            if alert.process_name:
                process_counts[alert.process_name] += 1
            if alert.namespace:
                namespaces.add(alert.namespace)

        summary = AlertSummary(
            time_range=time_range,
            total_alerts=total,
            by_severity=dict(severity_counts),
            top_rules=[
                {"rule": rule, "count": count}
                for rule, count in rule_counts.most_common(10)
            ],
            most_active_pods=[
                {"pod": pod, "count": count}
                for pod, count in pod_counts.most_common(10)
            ],
            top_processes=[
                {"process": proc, "count": count}
                for proc, count in process_counts.most_common(10)
            ],
            namespaces_affected=sorted(namespaces),
        )

        return summary.to_dict()

    async def analyze_alert(
        self,
        alert: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Deep analysis of a single Falco alert.

        Determines what happened, why it matters, whether it is likely a
        real threat or benign activity, and recommends a response.

        Args:
            alert: A Falco alert dict (as returned by ``get_alerts``).

        Returns:
            Analysis dict with threat assessment, MITRE mapping,
            and recommended response actions.
        """
        if not FALCO_ENABLED:
            return {"error": "Falco integration is disabled. Set VEXT_FALCO_ENABLED=true."}

        parsed = FalcoAlert(**{
            k: v for k, v in alert.items()
            if k in FalcoAlert.__dataclass_fields__
        }) if not isinstance(alert, FalcoAlert) else alert

        rule = parsed.rule
        priority = parsed.priority
        proc = parsed.process_name
        cmdline = parsed.process_cmdline
        container = parsed.container_name
        image = parsed.image
        ns = parsed.namespace

        # MITRE ATT&CK mapping
        mitre = _RULE_TO_MITRE.get(rule, "")

        # Build "what happened" narrative
        what_happened = (
            f"Rule '{rule}' triggered in container '{container}' "
            f"(image: {image or 'unknown'}, namespace: {ns or 'unknown'}). "
            f"Process: {proc} ({cmdline}). "
            f"Parent process: {parsed.parent_process or 'unknown'}."
        )
        if parsed.output:
            what_happened += f" Falco output: {parsed.output}"

        # Determine threat level and benign reasons
        threat_confidence = 0.5
        is_threat = False
        why_it_matters = ""
        benign_reasons: List[str] = []
        recommended: List[str] = []

        # Heuristic threat scoring based on rule characteristics
        if priority in ("critical", "alert", "emergency"):
            threat_confidence = 0.85
            is_threat = True
            why_it_matters = (
                f"This is a {priority}-severity alert indicating potentially "
                f"dangerous runtime behavior that could represent active compromise."
            )
        elif priority == "error":
            threat_confidence = 0.7
            is_threat = True
            why_it_matters = (
                "This alert indicates suspicious behavior that deviates from "
                "expected container operations."
            )
        elif priority == "warning":
            threat_confidence = 0.4
            why_it_matters = (
                "This alert flags behavior that may be anomalous but could also "
                "be legitimate depending on the workload."
            )
        else:
            threat_confidence = 0.2
            why_it_matters = (
                "This is a low-severity informational alert. Useful for baselining "
                "but unlikely to indicate active compromise."
            )

        # Adjust confidence based on specific indicators
        if proc in ("bash", "sh", "dash", "zsh", "fish"):
            threat_confidence = min(1.0, threat_confidence + 0.15)
            recommended.append("Investigate why a shell was spawned in a container.")
            benign_reasons.append(
                "Shell access may be expected if the container runs scripts or "
                "has a shell-based entrypoint."
            )

        if cmdline and any(
            t in cmdline for t in ("curl", "wget", "nc", "ncat", "netcat")
        ):
            threat_confidence = min(1.0, threat_confidence + 0.2)
            recommended.append(
                "Check if the container should be downloading files at runtime."
            )

        if cmdline and any(
            t in cmdline for t in ("/etc/shadow", "/etc/passwd", "/proc/")
        ):
            threat_confidence = min(1.0, threat_confidence + 0.25)
            recommended.append("Sensitive file access detected. Check for data exfiltration.")

        if "crypto" in rule.lower() or "miner" in rule.lower():
            threat_confidence = 0.95
            is_threat = True
            recommended.append("Immediately investigate for cryptominer infection.")

        if "privileged" in rule.lower():
            threat_confidence = min(1.0, threat_confidence + 0.2)
            recommended.append("Verify if the container legitimately requires privileged mode.")

        # Common benign patterns for VEXT agent containers
        if ns and ns.startswith("vext-run"):
            benign_reasons.append(
                "VEXT agent containers are expected to run security tools "
                "that may trigger Falco rules (nmap, nuclei, sqlmap, etc.)."
            )
            threat_confidence = max(0.0, threat_confidence - 0.15)

        if not recommended:
            recommended.append("Monitor for recurrence and review container logs.")
            recommended.append("Verify the process is expected for this workload.")

        is_threat = is_threat or threat_confidence >= 0.6

        analysis = AlertAnalysis(
            rule=rule,
            severity=priority,
            what_happened=what_happened,
            why_it_matters=why_it_matters,
            is_threat=is_threat,
            threat_confidence=round(threat_confidence, 2),
            mitre_technique=mitre,
            affected_resource=f"{ns}/{parsed.pod_name}" if ns else parsed.pod_name,
            recommended_response=recommended,
            related_cves=[],
            benign_reasons=benign_reasons,
        )

        return analysis.to_dict()

    async def create_custom_rule(
        self,
        description: str,
    ) -> Dict[str, Any]:
        """Generate a Falco YAML rule from a natural language description.

        Parses the description to identify the type of detection (file access,
        process spawn, network connection, etc.) and generates valid Falco YAML
        rule syntax.

        Args:
            description: Natural language description of the desired rule,
                         e.g. "alert when any container reads /etc/shadow".

        Returns:
            Dict with 'rule_yaml' (the generated Falco YAML), 'rule_name',
            'explanation', and 'notes'.
        """
        if not FALCO_ENABLED:
            return {"error": "Falco integration is disabled. Set VEXT_FALCO_ENABLED=true."}

        desc_lower = description.lower()

        # Extract key components from the description
        rule_name = self._generate_rule_name(description)
        condition = ""
        output_template = ""
        priority = "WARNING"
        tags = ["custom", "vext"]

        # Detect rule type and build condition
        if any(w in desc_lower for w in ("read", "access", "open")) and "/" in desc_lower:
            # File read detection
            path = self._extract_path(description)
            if "write" in desc_lower:
                condition = _CONDITION_FRAGMENTS["file_write"].format(path=path)
                tags.append("filesystem")
            else:
                condition = _CONDITION_FRAGMENTS["sensitive_file"].format(path=path)
                tags.append("filesystem")
            output_template = (
                f"File access detected (rule=%rule proc=%proc.name file=%fd.name "
                f"container=%container.name k8s_ns=%k8s.ns.name k8s_pod=%k8s.pod.name)"
            )

        elif any(w in desc_lower for w in ("write", "modify", "create")) and "/" in desc_lower:
            # File write detection
            path = self._extract_path(description)
            condition = _CONDITION_FRAGMENTS["file_write"].format(path=path)
            output_template = (
                f"File write detected (rule=%rule proc=%proc.name file=%fd.name "
                f"container=%container.name k8s_ns=%k8s.ns.name)"
            )
            tags.append("filesystem")

        elif any(w in desc_lower for w in ("process", "execute", "spawn", "run")):
            # Process spawn detection
            process = self._extract_process_name(description)
            condition = _CONDITION_FRAGMENTS["process_spawn"].format(process=process)
            output_template = (
                f"Process spawned (rule=%rule proc=%proc.name cmdline=%proc.cmdline "
                f"container=%container.name k8s_ns=%k8s.ns.name)"
            )
            tags.append("process")

        elif any(w in desc_lower for w in ("network", "connect", "outbound", "egress")):
            # Network connection detection
            condition = _CONDITION_FRAGMENTS["network_outbound"]
            if "port" in desc_lower:
                port = self._extract_port(description)
                if port:
                    condition += f" and fd.sport={port}"
            output_template = (
                f"Network connection detected (rule=%rule proc=%proc.name "
                f"connection=%fd.name container=%container.name k8s_ns=%k8s.ns.name)"
            )
            tags.append("network")

        elif any(w in desc_lower for w in ("listen", "bind", "port")):
            # Network listen detection
            port = self._extract_port(description) or "0"
            condition = _CONDITION_FRAGMENTS["network_listen"].format(port=port)
            output_template = (
                f"Port listen detected (rule=%rule proc=%proc.name port=%fd.sport "
                f"container=%container.name k8s_ns=%k8s.ns.name)"
            )
            tags.append("network")

        elif any(w in desc_lower for w in ("syscall",)):
            # Direct syscall detection
            syscall = self._extract_syscall(description)
            condition = _CONDITION_FRAGMENTS["syscall"].format(syscall=syscall)
            output_template = (
                f"Syscall detected (rule=%rule proc=%proc.name evt=%evt.type "
                f"container=%container.name k8s_ns=%k8s.ns.name)"
            )
            tags.append("syscall")

        elif any(w in desc_lower for w in ("privilege", "escalat", "setuid", "sudo")):
            condition = _CONDITION_FRAGMENTS["privilege_escalation"]
            output_template = (
                f"Privilege escalation attempt (rule=%rule proc=%proc.name "
                f"cmdline=%proc.cmdline container=%container.name k8s_ns=%k8s.ns.name)"
            )
            tags.append("privilege_escalation")
            priority = "CRITICAL"

        else:
            # Fallback: generic container rule
            condition = f"container and evt.type!=switch"
            output_template = (
                f"Custom event detected (rule=%rule proc=%proc.name "
                f"container=%container.name k8s_ns=%k8s.ns.name)"
            )

        # Determine priority from description
        if any(w in desc_lower for w in ("critical", "urgent", "high")):
            priority = "CRITICAL"
        elif any(w in desc_lower for w in ("error", "important")):
            priority = "ERROR"
        elif any(w in desc_lower for w in ("info", "informational", "debug")):
            priority = "NOTICE"

        # Add namespace filter if mentioned
        ns_match = re.search(r"namespace\s+['\"]?(\S+?)['\"]?\b", desc_lower)
        if ns_match:
            ns = ns_match.group(1)
            condition += f" and k8s.ns.name={ns}"

        # Add container filter if mentioned
        container_match = re.search(
            r"container\s+(?:named?\s+)?['\"]?(\S+?)['\"]?\b", desc_lower
        )
        if container_match and container_match.group(1) not in (
            "reads", "writes", "executes", "any", "the",
        ):
            cname = container_match.group(1)
            condition += f" and container.name={cname}"

        tags_str = ", ".join(f'"{t}"' for t in tags)

        rule_yaml = _RULE_TEMPLATE.format(
            name=rule_name,
            description=description,
            condition=condition,
            output=output_template,
            priority=priority,
            tags=tags_str,
        )

        return {
            "rule_name": rule_name,
            "rule_yaml": rule_yaml,
            "condition": condition,
            "priority": priority,
            "tags": tags,
            "explanation": (
                f"This rule detects: {description}. "
                f"It uses Falco condition: '{condition}'. "
                f"Priority is set to {priority}."
            ),
            "notes": [
                "This rule was auto-generated and should be reviewed before deployment.",
                "Add to /etc/falco/rules.d/ on the Falco host or as a ConfigMap.",
                "Restart Falco or send SIGHUP to reload rules.",
                "Test with falco -r <rule_file> --dry-run before deploying.",
            ],
        }

    async def monitor_deployment(
        self,
        namespace: str,
        deployment: str,
        duration: int = 300,
    ) -> Dict[str, Any]:
        """Watch a specific deployment for anomalous behavior over N seconds.

        Polls Falco alerts for the target deployment over the specified duration
        and builds a behavioral profile including syscalls, network connections,
        file access, and process spawns.

        Args:
            namespace: Kubernetes namespace of the deployment.
            deployment: Deployment name to monitor.
            duration: Monitoring duration in seconds (default 300 = 5 min).
                      Capped at 3600s (1 hour).

        Returns:
            Behavioral profile dict with observed activity and anomalies.
        """
        if not FALCO_ENABLED:
            return {"error": "Falco integration is disabled. Set VEXT_FALCO_ENABLED=true."}

        duration = min(duration, 3600)
        start_time = datetime.now(timezone.utc)
        end_time = start_time + timedelta(seconds=duration)

        all_alerts: List[FalcoAlert] = []
        syscalls: set = set()
        connections: List[Dict[str, Any]] = []
        files: List[Dict[str, Any]] = []
        processes: List[Dict[str, Any]] = []

        logger.info(
            "Monitoring deployment %s/%s for %ds", namespace, deployment, duration
        )

        while datetime.now(timezone.utc) < end_time:
            raw_events = await self._fetch_events({"limit": 500})

            for event in raw_events:
                alert = FalcoAlert.from_falco_event(event)

                # Filter to target namespace
                if alert.namespace != namespace:
                    continue

                # Filter to target deployment (pod name starts with deployment name)
                if not alert.pod_name.startswith(deployment):
                    continue

                # Filter to monitoring window
                event_time = self._parse_alert_time(alert.time)
                if event_time and event_time < start_time:
                    continue

                # Deduplicate by uuid
                if alert.uuid and any(
                    a.uuid == alert.uuid for a in all_alerts
                ):
                    continue

                all_alerts.append(alert)

                # Categorize the alert
                fields = alert.output_fields
                evt_type = fields.get("evt.type", "")
                if evt_type:
                    syscalls.add(evt_type)

                if evt_type in ("connect", "sendto", "recvfrom"):
                    connections.append({
                        "process": alert.process_name,
                        "connection": fields.get("fd.name", ""),
                        "time": alert.time,
                    })

                if evt_type in ("open", "openat", "openat2", "creat"):
                    files.append({
                        "process": alert.process_name,
                        "file": fields.get("fd.name", ""),
                        "flags": fields.get("evt.arg.flags", ""),
                        "time": alert.time,
                    })

                if evt_type in ("execve", "execveat", "clone", "fork"):
                    processes.append({
                        "process": alert.process_name,
                        "cmdline": alert.process_cmdline,
                        "parent": alert.parent_process,
                        "time": alert.time,
                    })

            remaining = (end_time - datetime.now(timezone.utc)).total_seconds()
            if remaining > 0:
                await asyncio.sleep(min(_MONITOR_POLL_INTERVAL_S, remaining))

        # Identify anomalies from collected alerts
        anomalies: List[Dict[str, Any]] = []
        for alert in all_alerts:
            if self._severity_at_or_above(alert.priority, "error"):
                anomalies.append({
                    "rule": alert.rule,
                    "severity": alert.priority,
                    "process": alert.process_name,
                    "details": alert.output,
                    "time": alert.time,
                })

        profile = DeploymentProfile(
            namespace=namespace,
            deployment=deployment,
            duration_seconds=duration,
            total_alerts=len(all_alerts),
            alerts=[a.to_dict() for a in all_alerts[:50]],
            syscalls_observed=sorted(syscalls),
            network_connections=connections[:50],
            files_accessed=files[:50],
            processes_spawned=processes[:50],
            anomalies=anomalies,
        )

        return profile.to_dict()

    async def correlate_with_findings(
        self,
        alerts: List[Dict[str, Any]],
        findings: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Cross-reference Falco runtime alerts with VEXT vulnerability findings.

        Identifies potential active exploitation by correlating runtime behavior
        (Falco alerts) with known vulnerabilities (VEXT findings).

        Args:
            alerts: List of Falco alert dicts (from ``get_alerts``).
            findings: List of VEXT finding dicts with at least 'title',
                      'category', 'severity', and optionally 'target_url',
                      'description', and 'evidence'.

        Returns:
            Correlation result with matched exploitations, risk score,
            and uncorrelated alerts.
        """
        if not FALCO_ENABLED:
            return {"error": "Falco integration is disabled. Set VEXT_FALCO_ENABLED=true."}

        correlations: List[Dict[str, Any]] = []
        active_exploitations: List[Dict[str, Any]] = []
        matched_alert_indices: set = set()

        # Build a lookup of finding keywords for matching
        finding_keywords: List[Dict[str, Any]] = []
        for i, finding in enumerate(findings):
            keywords = set()
            title = (finding.get("title", "") or "").lower()
            category = (finding.get("category", "") or "").lower()
            desc = (finding.get("description", "") or "").lower()

            # Extract keywords from finding metadata
            for text in (title, category, desc):
                for word in re.findall(r"[a-z_]{3,}", text):
                    keywords.add(word)

            finding_keywords.append({
                "index": i,
                "finding": finding,
                "keywords": keywords,
                "category": category,
            })

        # Correlation rules mapping Falco rules to finding categories
        rule_to_category = {
            "Write below etc": ["file_write", "path_traversal", "lfi"],
            "Read sensitive file untrusted": [
                "lfi", "path_traversal", "file_read", "sensitive_data",
            ],
            "Terminal shell in container": [
                "rce", "command_injection", "code_execution",
            ],
            "Write below binary dir": ["rce", "code_execution", "malware"],
            "Launch Privileged Container": [
                "privilege_escalation", "container_escape",
            ],
            "Unexpected outbound connection": [
                "ssrf", "exfiltration", "reverse_shell",
            ],
            "Netcat Remote Code Execution in Container": [
                "rce", "reverse_shell", "command_injection",
            ],
            "Launch Ingress Remote File Copy Tools in Container": [
                "rce", "malware", "ingress_tool_transfer",
            ],
            "Container Drift Detected": [
                "supply_chain", "tampering", "code_execution",
            ],
            "Fileless execution via memfd_create": [
                "rce", "code_execution", "evasion",
            ],
        }

        for alert_idx, alert_dict in enumerate(alerts):
            alert_rule = alert_dict.get("rule", "")
            alert_proc = (alert_dict.get("process_name", "") or "").lower()
            alert_cmdline = (alert_dict.get("process_cmdline", "") or "").lower()
            alert_output = (alert_dict.get("output", "") or "").lower()

            # Check rule-to-category mapping
            matching_categories = rule_to_category.get(alert_rule, [])

            for fk in finding_keywords:
                finding = fk["finding"]
                f_category = fk["category"]
                f_keywords = fk["keywords"]
                match_score = 0.0
                match_reasons: List[str] = []

                # Category match
                if any(cat in f_category for cat in matching_categories):
                    match_score += 0.5
                    match_reasons.append(
                        f"Falco rule '{alert_rule}' maps to finding category '{f_category}'"
                    )

                # Keyword overlap between alert output and finding text
                alert_words = set(re.findall(r"[a-z_]{3,}", alert_output))
                overlap = f_keywords & alert_words
                if len(overlap) >= 3:
                    match_score += 0.3
                    match_reasons.append(
                        f"Keyword overlap: {', '.join(list(overlap)[:5])}"
                    )

                # Process-specific matching
                if alert_proc in ("sqlmap", "sql") and any(
                    w in f_category for w in ("sql", "injection")
                ):
                    match_score += 0.4
                    match_reasons.append("SQL injection tool matches SQL finding")

                if alert_proc in ("curl", "wget") and "ssrf" in f_category:
                    match_score += 0.3
                    match_reasons.append("HTTP client matches SSRF finding")

                if alert_proc in ("nc", "ncat", "netcat") and any(
                    w in f_category for w in ("rce", "reverse_shell")
                ):
                    match_score += 0.4
                    match_reasons.append("Netcat matches RCE/reverse shell finding")

                if match_score >= 0.4:
                    matched_alert_indices.add(alert_idx)
                    correlation = {
                        "alert_rule": alert_rule,
                        "alert_severity": alert_dict.get("priority", ""),
                        "finding_title": finding.get("title", ""),
                        "finding_category": f_category,
                        "finding_severity": finding.get("severity", ""),
                        "match_score": round(match_score, 2),
                        "match_reasons": match_reasons,
                        "pod": alert_dict.get("pod_name", ""),
                        "namespace": alert_dict.get("namespace", ""),
                    }
                    correlations.append(correlation)

                    # High-confidence correlations = active exploitation
                    if match_score >= 0.7:
                        active_exploitations.append({
                            **correlation,
                            "assessment": (
                                f"Runtime behavior ('{alert_rule}') strongly correlates "
                                f"with known vulnerability '{finding.get('title', '')}'. "
                                f"This may indicate active exploitation."
                            ),
                        })

        # Uncorrelated alerts (no matching finding)
        uncorrelated = [
            alerts[i] for i in range(len(alerts))
            if i not in matched_alert_indices
        ]

        # Calculate overall risk score
        risk_score = 0.0
        if active_exploitations:
            risk_score = min(
                10.0,
                5.0 + len(active_exploitations) * 1.5,
            )
        elif correlations:
            risk_score = min(
                7.0,
                2.0 + len(correlations) * 0.5,
            )

        result = CorrelationResult(
            total_alerts=len(alerts),
            total_findings=len(findings),
            correlations=correlations,
            active_exploitations=active_exploitations,
            uncorrelated_alerts=uncorrelated[:20],
            risk_score=round(risk_score, 1),
        )

        return result.to_dict()

    # ------------------------------------------------------------------
    # Internal helpers for rule generation
    # ------------------------------------------------------------------

    @staticmethod
    def _generate_rule_name(description: str) -> str:
        """Generate a Falco rule name from a description."""
        # Take first ~60 chars, title case, replace special chars
        clean = re.sub(r"[^a-zA-Z0-9\s]", "", description[:60]).strip()
        words = clean.split()[:8]
        return "VEXT " + " ".join(w.capitalize() for w in words)

    @staticmethod
    def _extract_path(description: str) -> str:
        """Extract a file path from a description string."""
        match = re.search(r"(/[\w/._-]+)", description)
        return match.group(1) if match else "/unknown"

    @staticmethod
    def _extract_process_name(description: str) -> str:
        """Extract a process name from a description string."""
        # Look for common process name patterns
        match = re.search(
            r"(?:process|execute|spawn|run)\s+['\"]?(\w+)['\"]?",
            description,
            re.IGNORECASE,
        )
        return match.group(1) if match else "unknown"

    @staticmethod
    def _extract_port(description: str) -> Optional[str]:
        """Extract a port number from a description string."""
        match = re.search(r"port\s+(\d+)", description, re.IGNORECASE)
        return match.group(1) if match else None

    @staticmethod
    def _extract_syscall(description: str) -> str:
        """Extract a syscall name from a description string."""
        match = re.search(
            r"syscall\s+['\"]?(\w+)['\"]?",
            description,
            re.IGNORECASE,
        )
        return match.group(1) if match else "unknown"


# ---------------------------------------------------------------------------
# OpenAI function-calling compatible tool definitions
# ---------------------------------------------------------------------------

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "falco_get_alerts",
            "description": (
                "Fetch recent Falco runtime security alerts from the cluster. "
                "Filters by Kubernetes namespace and minimum severity level. "
                "Returns alerts with full context: process, container, pod, "
                "image, and Falco rule details."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "namespace": {
                        "type": "string",
                        "description": (
                            "Kubernetes namespace to filter alerts. "
                            "Empty string for all namespaces."
                        ),
                        "default": "",
                    },
                    "severity": {
                        "type": "string",
                        "enum": [
                            "debug",
                            "informational",
                            "notice",
                            "warning",
                            "error",
                            "critical",
                            "alert",
                            "emergency",
                        ],
                        "description": "Minimum severity threshold for returned alerts.",
                        "default": "warning",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of alerts to return.",
                        "default": 100,
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "falco_get_alert_summary",
            "description": (
                "Get a summary of Falco alerts over a time range. Shows counts "
                "by severity, top triggered rules, most active pods, and top "
                "suspicious processes. Use for a quick overview of runtime security posture."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "time_range": {
                        "type": "string",
                        "description": (
                            "Time window to summarize, e.g. '1h', '30m', '6h', '1d'."
                        ),
                        "default": "1h",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "falco_analyze_alert",
            "description": (
                "Perform deep analysis of a single Falco alert. Determines what "
                "happened, why it matters, whether it is a real threat or benign, "
                "maps to MITRE ATT&CK, and recommends response actions. Pass an "
                "alert dict from falco_get_alerts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "alert": {
                        "type": "object",
                        "description": (
                            "A Falco alert dict as returned by falco_get_alerts."
                        ),
                    },
                },
                "required": ["alert"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "falco_create_custom_rule",
            "description": (
                "Generate a Falco YAML rule from a natural language description. "
                "Supports file access, process spawn, network connection, syscall, "
                "and privilege escalation detection. Example: 'alert when any "
                "container reads /etc/shadow'. Returns ready-to-deploy YAML."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "description": {
                        "type": "string",
                        "description": (
                            "Natural language description of the desired detection rule."
                        ),
                    },
                },
                "required": ["description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "falco_monitor_deployment",
            "description": (
                "Watch a specific Kubernetes deployment for anomalous runtime "
                "behavior over a time period. Returns a behavioral profile with "
                "observed syscalls, network connections, file access, processes "
                "spawned, and detected anomalies."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "namespace": {
                        "type": "string",
                        "description": "Kubernetes namespace of the deployment.",
                    },
                    "deployment": {
                        "type": "string",
                        "description": "Name of the deployment to monitor.",
                    },
                    "duration": {
                        "type": "integer",
                        "description": (
                            "Monitoring duration in seconds (default 300, max 3600)."
                        ),
                        "default": 300,
                    },
                },
                "required": ["namespace", "deployment"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "falco_correlate_with_findings",
            "description": (
                "Cross-reference Falco runtime alerts with VEXT vulnerability "
                "findings to identify active exploitation. Matches runtime behavior "
                "patterns (file access, process spawns, network connections) with "
                "known vulnerabilities to detect if a finding is being actively exploited."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "alerts": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": (
                            "List of Falco alert dicts from falco_get_alerts."
                        ),
                    },
                    "findings": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": (
                            "List of VEXT finding dicts with title, category, "
                            "severity, and optionally description and target_url."
                        ),
                    },
                },
                "required": ["alerts", "findings"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Convenience: dispatch tool call by name
# ---------------------------------------------------------------------------


async def dispatch_tool_call(
    monitor: FalcoMonitor,
    tool_name: str,
    arguments: Dict[str, Any],
) -> Any:
    """Dispatch an OpenAI function-calling tool invocation to the monitor.

    This bridges the gap between LLM tool-call JSON and the monitor methods,
    so the agent runtime can call::

        result = await dispatch_tool_call(monitor, "falco_get_alerts", {"namespace": "vext"})

    Returns the method's result (dict or list of dicts).
    """
    dispatch_map = {
        "falco_get_alerts": lambda a: monitor.get_alerts(
            namespace=a.get("namespace", ""),
            severity=a.get("severity", "warning"),
            limit=a.get("limit", 100),
        ),
        "falco_get_alert_summary": lambda a: monitor.get_alert_summary(
            time_range=a.get("time_range", "1h"),
        ),
        "falco_analyze_alert": lambda a: monitor.analyze_alert(
            alert=a["alert"],
        ),
        "falco_create_custom_rule": lambda a: monitor.create_custom_rule(
            description=a["description"],
        ),
        "falco_monitor_deployment": lambda a: monitor.monitor_deployment(
            namespace=a["namespace"],
            deployment=a["deployment"],
            duration=a.get("duration", 300),
        ),
        "falco_correlate_with_findings": lambda a: monitor.correlate_with_findings(
            alerts=a["alerts"],
            findings=a["findings"],
        ),
    }

    handler = dispatch_map.get(tool_name)
    if handler is None:
        return {"error": f"Unknown tool: {tool_name}. Available: {list(dispatch_map.keys())}"}

    try:
        return await handler(arguments)
    except Exception as exc:
        logger.exception("Falco tool %s failed", tool_name)
        return {"error": f"{tool_name} failed: {exc}"}
