"""
Digital Twin Attack Simulator — Pentest without touching production.

Builds a virtual model of the target's infrastructure from reconnaissance data,
then runs thousands of attack simulations against the model to identify the
highest-impact compromise paths — without sending a single packet to the real target.

Use cases:
- Pre-run planning: simulate before attacking to optimize agent allocation
- Risk assessment: "what if" scenarios without production risk
- OT/ICS security: test critical infrastructure safely
- Compliance: demonstrate attack paths for auditors without exploitation

The twin is built from:
1. Reconnaissance data (subdomains, ports, tech stack, endpoints)
2. Historical findings from similar targets
3. Known vulnerability databases (CVE/CWE)
4. Predictive intelligence from the Security Intelligence Network
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Twin model data structures
# ---------------------------------------------------------------------------

@dataclass
class TwinService:
    """A service in the digital twin."""
    service_id: str = ""
    hostname: str = ""
    port: int = 0
    protocol: str = "http"                  # http, https, tcp, udp
    service_type: str = ""                  # web_app, api, database, cache, message_queue
    technology: str = ""                    # express, django, postgres, redis, etc.
    version: str = ""
    endpoints: List[Dict[str, Any]] = field(default_factory=list)  # [{path, method, params}]
    auth_required: bool = False
    auth_type: str = ""                     # none, jwt, session, api_key, basic
    known_vulns: List[str] = field(default_factory=list)   # CVE IDs or vuln types
    predicted_vulns: List[Dict[str, Any]] = field(default_factory=list)  # From predictive engine
    defense_posture: str = "unknown"        # none, basic, moderate, strong
    connections: List[str] = field(default_factory=list)    # service_ids this connects to
    internal: bool = False                  # Internal service (not externally accessible)

    def __post_init__(self):
        if not self.service_id:
            self.service_id = f"svc-{uuid.uuid4().hex[:8]}"


@dataclass
class TwinDataFlow:
    """A data flow between services."""
    flow_id: str = ""
    from_service: str = ""
    to_service: str = ""
    data_types: List[str] = field(default_factory=list)    # credentials, user_data, api_keys, etc.
    protocol: str = ""                      # http, grpc, tcp, redis_pub
    encrypted: bool = True
    auth_required: bool = True
    rate_limited: bool = False

    def __post_init__(self):
        if not self.flow_id:
            self.flow_id = f"flow-{uuid.uuid4().hex[:8]}"


@dataclass
class TwinNetworkZone:
    """A network zone (DMZ, internal, database, etc.)."""
    zone_id: str = ""
    name: str = ""                          # dmz, internal, database, management
    services: List[str] = field(default_factory=list)  # service_ids
    accessible_from: List[str] = field(default_factory=list)  # zone_ids
    firewall_rules: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class DigitalTwin:
    """Complete digital twin of a target infrastructure."""
    twin_id: str = ""
    target_domain: str = ""
    created_at: float = 0.0
    services: Dict[str, TwinService] = field(default_factory=dict)
    data_flows: Dict[str, TwinDataFlow] = field(default_factory=dict)
    zones: Dict[str, TwinNetworkZone] = field(default_factory=dict)
    attack_surface_score: float = 0.0       # 0-100
    total_endpoints: int = 0
    total_vuln_predictions: int = 0

    def __post_init__(self):
        if not self.twin_id:
            self.twin_id = f"twin-{uuid.uuid4().hex[:12]}"
        if not self.created_at:
            self.created_at = time.time()


# ---------------------------------------------------------------------------
# Simulation data structures
# ---------------------------------------------------------------------------

@dataclass
class SimulatedAttack:
    """A single simulated attack step."""
    step_id: str = ""
    target_service: str = ""
    target_endpoint: str = ""
    attack_type: str = ""                   # sqli, xss, ssrf, auth_bypass, etc.
    success_probability: float = 0.0
    simulated_success: bool = False
    data_obtained: List[str] = field(default_factory=list)
    access_gained: str = ""                 # none, read, write, admin, shell
    detection_probability: float = 0.0
    prerequisites: List[str] = field(default_factory=list)  # step_ids that must succeed first


@dataclass
class SimulatedChain:
    """A complete simulated attack chain."""
    chain_id: str = ""
    steps: List[SimulatedAttack] = field(default_factory=list)
    total_success_probability: float = 0.0
    total_detection_probability: float = 0.0
    final_impact: str = ""                  # data_breach, full_compromise, denial_of_service
    blast_radius: List[str] = field(default_factory=list)  # Compromised service_ids
    time_to_compromise_minutes: float = 0.0
    remediation_fix: str = ""               # Single fix that breaks this chain


@dataclass
class SimulationReport:
    """Results of running attack simulations against the twin."""
    twin_id: str = ""
    simulations_run: int = 0
    chains_discovered: int = 0
    critical_chains: int = 0
    avg_success_probability: float = 0.0
    top_chains: List[SimulatedChain] = field(default_factory=list)
    most_vulnerable_services: List[Dict[str, Any]] = field(default_factory=list)
    recommended_fixes: List[Dict[str, Any]] = field(default_factory=list)
    attack_surface_heatmap: Dict[str, float] = field(default_factory=dict)
    generated_at: float = 0.0


# ---------------------------------------------------------------------------
# Digital Twin Builder
# ---------------------------------------------------------------------------

class DigitalTwinBuilder:
    """Builds a digital twin from reconnaissance data."""

    def __init__(self, intelligence_network=None, predictive_engine=None):
        self._intelligence = intelligence_network
        self._predictive = predictive_engine

    def build_from_recon(
        self,
        target_domain: str,
        subdomains: List[str] = None,
        ports: Dict[str, List[int]] = None,
        tech_stack: Dict[str, str] = None,
        endpoints: List[Dict[str, Any]] = None,
        api_schema: Dict[str, Any] = None,
    ) -> DigitalTwin:
        """
        Build a digital twin from reconnaissance data.

        This is called after the RECON phase with all discovered information.
        """
        twin = DigitalTwin(target_domain=target_domain)

        # Create services from subdomains + ports
        all_hosts = [target_domain] + (subdomains or [])
        for host in all_hosts:
            host_ports = (ports or {}).get(host, [80, 443])
            for port in host_ports:
                svc = self._create_service(host, port, tech_stack or {})
                twin.services[svc.service_id] = svc

        # Add endpoints to web services
        if endpoints:
            self._distribute_endpoints(twin, endpoints)

        # Add API schema endpoints
        if api_schema:
            self._add_api_schema(twin, api_schema)

        # Infer internal architecture
        self._infer_architecture(twin, tech_stack or {})

        # Add vulnerability predictions
        self._add_predictions(twin, tech_stack or {})

        # Calculate attack surface score
        twin.attack_surface_score = self._calculate_attack_surface(twin)
        twin.total_endpoints = sum(len(svc.endpoints) for svc in twin.services.values())
        twin.total_vuln_predictions = sum(len(svc.predicted_vulns) for svc in twin.services.values())

        logger.info(
            "DigitalTwin: built twin for %s — %d services, %d endpoints, %d vuln predictions, surface score: %.1f",
            target_domain, len(twin.services), twin.total_endpoints,
            twin.total_vuln_predictions, twin.attack_surface_score,
        )
        return twin

    def _create_service(self, host: str, port: int, tech_stack: Dict[str, str]) -> TwinService:
        """Create a service from host:port."""
        protocol = "https" if port == 443 else "http" if port in (80, 8080, 8000) else "tcp"
        service_type = "web_app" if port in (80, 443, 8080, 8000, 3000) else "database" if port in (5432, 3306, 27017) else "cache" if port == 6379 else "api"
        technology = tech_stack.get("framework", "") or tech_stack.get("server", "")

        return TwinService(
            hostname=host,
            port=port,
            protocol=protocol,
            service_type=service_type,
            technology=technology,
            version=tech_stack.get("version", ""),
            internal=not any(
                host.endswith(ext) for ext in [".com", ".org", ".net", ".io", ".dev", ".app"]
            ),
        )

    def _distribute_endpoints(self, twin: DigitalTwin, endpoints: List[Dict[str, Any]]) -> None:
        """Distribute discovered endpoints to appropriate services."""
        web_services = [s for s in twin.services.values() if s.service_type in ("web_app", "api")]
        if not web_services:
            return

        for endpoint in endpoints:
            path = endpoint.get("path", endpoint.get("url", ""))
            # Route to most appropriate service
            target_svc = web_services[0]  # Default to first web service
            for svc in web_services:
                if svc.hostname in path:
                    target_svc = svc
                    break

            target_svc.endpoints.append({
                "path": path,
                "method": endpoint.get("method", "GET"),
                "params": endpoint.get("params", []),
                "auth_required": endpoint.get("auth_required", False),
            })

    def _add_api_schema(self, twin: DigitalTwin, schema: Dict[str, Any]) -> None:
        """Add OpenAPI/Swagger endpoints to the twin."""
        paths = schema.get("paths", {})
        api_services = [s for s in twin.services.values() if s.service_type == "api"]
        target_svc = api_services[0] if api_services else list(twin.services.values())[0] if twin.services else None
        if not target_svc:
            return

        for path, methods in paths.items():
            for method, details in methods.items():
                if method.upper() in ("GET", "POST", "PUT", "DELETE", "PATCH"):
                    params = []
                    for param in details.get("parameters", []):
                        params.append(param.get("name", ""))
                    target_svc.endpoints.append({
                        "path": path,
                        "method": method.upper(),
                        "params": params,
                        "auth_required": bool(details.get("security")),
                    })

    def _infer_architecture(self, twin: DigitalTwin, tech_stack: Dict[str, str]) -> None:
        """Infer internal architecture and data flows."""
        # Infer common internal services based on tech stack
        db_tech = tech_stack.get("database", "")
        if db_tech:
            db_svc = TwinService(
                hostname="db-internal",
                port=5432 if "postgres" in db_tech.lower() else 3306 if "mysql" in db_tech.lower() else 27017,
                protocol="tcp",
                service_type="database",
                technology=db_tech,
                internal=True,
            )
            twin.services[db_svc.service_id] = db_svc

            # Add data flows from web services to database
            for svc in twin.services.values():
                if svc.service_type in ("web_app", "api") and svc.service_id != db_svc.service_id:
                    flow = TwinDataFlow(
                        from_service=svc.service_id,
                        to_service=db_svc.service_id,
                        data_types=["user_data", "credentials", "application_data"],
                        protocol="tcp",
                        encrypted=False,  # Common: internal DB connections unencrypted
                    )
                    twin.data_flows[flow.flow_id] = flow
                    svc.connections.append(db_svc.service_id)

        # Infer Redis/cache if detected
        cache_tech = tech_stack.get("cache", "")
        if cache_tech or any("redis" in str(v).lower() for v in tech_stack.values()):
            cache_svc = TwinService(
                hostname="cache-internal",
                port=6379,
                protocol="tcp",
                service_type="cache",
                technology="redis",
                internal=True,
            )
            twin.services[cache_svc.service_id] = cache_svc

        # Create network zones
        dmz = TwinNetworkZone(
            name="dmz",
            services=[s.service_id for s in twin.services.values() if not s.internal],
            accessible_from=["internet"],
        )
        internal = TwinNetworkZone(
            name="internal",
            services=[s.service_id for s in twin.services.values() if s.internal],
            accessible_from=["dmz"],
        )
        twin.zones["dmz"] = dmz
        twin.zones["internal"] = internal

    def _add_predictions(self, twin: DigitalTwin, tech_stack: Dict[str, str]) -> None:
        """Add vulnerability predictions from intelligence network."""
        if not self._intelligence:
            return

        from apps.unified_agent.security_intelligence import TechFingerprint

        fp = TechFingerprint(
            frameworks=[tech_stack.get("framework", "")],
            languages=[tech_stack.get("language", "")],
            servers=[tech_stack.get("server", "")],
        )

        predictions = self._intelligence.predict_vulnerabilities(fp, top_k=15)

        for svc in twin.services.values():
            if svc.service_type in ("web_app", "api"):
                svc.predicted_vulns = predictions

    def _calculate_attack_surface(self, twin: DigitalTwin) -> float:
        """Calculate attack surface score (0-100)."""
        score = 0.0

        # More services = larger surface
        score += min(len(twin.services) * 5, 25)

        # More endpoints = larger surface
        total_endpoints = sum(len(s.endpoints) for s in twin.services.values())
        score += min(total_endpoints * 0.5, 25)

        # More predicted vulns = higher risk
        total_predictions = sum(len(s.predicted_vulns) for s in twin.services.values())
        score += min(total_predictions * 2, 25)

        # Unencrypted data flows
        unencrypted_flows = sum(1 for f in twin.data_flows.values() if not f.encrypted)
        score += min(unencrypted_flows * 5, 15)

        # Known CVEs
        total_cves = sum(len(s.known_vulns) for s in twin.services.values())
        score += min(total_cves * 3, 10)

        return min(score, 100.0)


# ---------------------------------------------------------------------------
# Attack Simulator
# ---------------------------------------------------------------------------

class AttackSimulator:
    """
    Runs attack simulations against a digital twin.

    Simulates thousands of attack paths without touching the real target.
    Uses probability models based on:
    - Vulnerability predictions from the intelligence network
    - Defense posture assessment
    - Historical success rates from similar targets
    """

    def __init__(self, intelligence_network=None):
        self._intelligence = intelligence_network

    def simulate(
        self,
        twin: DigitalTwin,
        num_simulations: int = 1000,
        max_chain_length: int = 6,
    ) -> SimulationReport:
        """
        Run attack simulations against the digital twin.

        Each simulation tries a random attack path from external entry to
        maximum impact, using probabilistic models for success/failure.
        """
        report = SimulationReport(
            twin_id=twin.twin_id,
            generated_at=time.time(),
        )

        all_chains: List[SimulatedChain] = []

        # Get entry points (externally accessible services)
        entry_services = [
            s for s in twin.services.values()
            if not s.internal and s.service_type in ("web_app", "api")
        ]

        if not entry_services:
            return report

        for _ in range(num_simulations):
            chain = self._simulate_single_attack(twin, entry_services, max_chain_length)
            if chain and chain.total_success_probability > 0.1:
                all_chains.append(chain)
            report.simulations_run += 1

        # Deduplicate and rank chains
        unique_chains = self._deduplicate_chains(all_chains)
        unique_chains.sort(key=lambda c: c.total_success_probability, reverse=True)

        report.chains_discovered = len(unique_chains)
        report.critical_chains = sum(1 for c in unique_chains if c.final_impact in ("full_compromise", "data_breach"))
        report.top_chains = unique_chains[:10]

        if unique_chains:
            report.avg_success_probability = sum(c.total_success_probability for c in unique_chains) / len(unique_chains)

        # Most vulnerable services
        vuln_counts: Counter = Counter()
        for chain in unique_chains:
            for step in chain.steps:
                if step.simulated_success:
                    vuln_counts[step.target_service] += 1

        report.most_vulnerable_services = [
            {"service_id": svc_id, "successful_attacks": count}
            for svc_id, count in vuln_counts.most_common(5)
        ]

        # Attack surface heatmap
        for svc in twin.services.values():
            report.attack_surface_heatmap[svc.service_id] = vuln_counts.get(svc.service_id, 0) / max(num_simulations, 1)

        # Recommended fixes
        report.recommended_fixes = self._generate_fix_recommendations(unique_chains, twin)

        logger.info(
            "AttackSimulator: %d simulations → %d chains (%d critical), avg success %.1f%%",
            report.simulations_run, report.chains_discovered,
            report.critical_chains, report.avg_success_probability * 100,
        )
        return report

    def _simulate_single_attack(
        self,
        twin: DigitalTwin,
        entry_services: List[TwinService],
        max_length: int,
    ) -> Optional[SimulatedChain]:
        """Simulate a single attack path."""
        chain = SimulatedChain()
        current_service = random.choice(entry_services)
        compromised: Set[str] = set()
        data_obtained: Set[str] = set()
        current_access = "none"

        for step_num in range(max_length):
            # Pick an attack based on predictions and current access
            attack = self._pick_attack(current_service, current_access, data_obtained)
            if not attack:
                break

            # Simulate the attack
            success = random.random() < attack["success_probability"]
            detection = random.random() < attack.get("detection_probability", 0.1)

            step = SimulatedAttack(
                step_id=f"sim-{uuid.uuid4().hex[:6]}",
                target_service=current_service.service_id,
                target_endpoint=attack.get("endpoint", ""),
                attack_type=attack["vuln_type"],
                success_probability=attack["success_probability"],
                simulated_success=success,
                data_obtained=attack.get("data_obtained", []),
                access_gained=attack.get("access_gained", "none"),
                detection_probability=attack.get("detection_probability", 0.1),
            )
            chain.steps.append(step)

            if not success:
                break

            # Update state
            compromised.add(current_service.service_id)
            data_obtained.update(attack.get("data_obtained", []))
            current_access = attack.get("access_gained", current_access)

            # Try to pivot to connected services
            if current_service.connections:
                next_svc_id = random.choice(current_service.connections)
                next_svc = twin.services.get(next_svc_id)
                if next_svc and next_svc.service_id not in compromised:
                    current_service = next_svc
                else:
                    break
            else:
                break

        # Calculate chain properties
        if chain.steps:
            chain.total_success_probability = 1.0
            chain.total_detection_probability = 0.0
            for step in chain.steps:
                chain.total_success_probability *= step.success_probability
                chain.total_detection_probability = 1 - (1 - chain.total_detection_probability) * (1 - step.detection_probability)

            chain.blast_radius = list(compromised)
            chain.final_impact = self._determine_impact(current_access, data_obtained)
            chain.time_to_compromise_minutes = len(chain.steps) * 5  # Rough estimate

        return chain if chain.steps else None

    def _pick_attack(
        self,
        service: TwinService,
        current_access: str,
        available_data: Set[str],
    ) -> Optional[Dict[str, Any]]:
        """Pick an attack to try based on service vulnerabilities and current state."""
        attacks = []

        # From predicted vulnerabilities
        for pred in service.predicted_vulns:
            prob = pred.get("probability", 0.3)

            # Adjust for defense posture
            if service.defense_posture == "strong":
                prob *= 0.3
            elif service.defense_posture == "moderate":
                prob *= 0.6

            # Adjust for auth requirement
            if service.auth_required and current_access == "none":
                if pred.get("vuln_type") not in ("auth_bypass", "credential_exposure"):
                    prob *= 0.1  # Very unlikely without auth

            attacks.append({
                "vuln_type": pred.get("vuln_type", "unknown"),
                "success_probability": min(prob, 0.95),
                "endpoint": pred.get("common_endpoints", [""])[0] if pred.get("common_endpoints") else "",
                "data_obtained": self._vuln_data_output(pred.get("vuln_type", "")),
                "access_gained": self._vuln_access_output(pred.get("vuln_type", "")),
                "detection_probability": 0.1 if service.defense_posture == "none" else 0.4,
            })

        # From known CVEs
        for cve in service.known_vulns:
            attacks.append({
                "vuln_type": "known_cve",
                "cve_id": cve,
                "success_probability": 0.7,  # Known vulns are likely exploitable
                "data_obtained": ["shell_access"],
                "access_gained": "shell",
                "detection_probability": 0.3,
            })

        if not attacks:
            return None

        # Weight by probability and pick
        total_weight = sum(a["success_probability"] for a in attacks)
        if total_weight == 0:
            return None

        r = random.random() * total_weight
        cumulative = 0
        for attack in attacks:
            cumulative += attack["success_probability"]
            if r <= cumulative:
                return attack

        return attacks[0]

    def _vuln_data_output(self, vuln_type: str) -> List[str]:
        """What data does exploiting this vuln type yield?"""
        outputs = {
            "sqli": ["database_records", "credentials"],
            "ssrf": ["internal_responses", "cloud_metadata"],
            "idor": ["user_records"],
            "path_traversal": ["config_files", "source_code"],
            "credential_exposure": ["passwords", "api_keys"],
            "xss_stored": ["session_tokens"],
            "auth_bypass": ["admin_access"],
            "command_injection": ["shell_access"],
            "rce": ["full_system_access"],
        }
        return outputs.get(vuln_type, [])

    def _vuln_access_output(self, vuln_type: str) -> str:
        """What access level does exploiting this vuln type grant?"""
        access = {
            "sqli": "read",
            "ssrf": "read",
            "idor": "read",
            "auth_bypass": "admin",
            "privilege_escalation": "admin",
            "command_injection": "shell",
            "rce": "shell",
        }
        return access.get(vuln_type, "read")

    def _determine_impact(self, access_level: str, data_obtained: Set[str]) -> str:
        """Determine the final impact of a simulated chain."""
        if access_level == "shell" or "full_system_access" in data_obtained:
            return "full_compromise"
        elif "credentials" in data_obtained or "database_records" in data_obtained:
            return "data_breach"
        elif access_level == "admin":
            return "admin_takeover"
        elif data_obtained:
            return "information_disclosure"
        return "limited"

    def _deduplicate_chains(self, chains: List[SimulatedChain]) -> List[SimulatedChain]:
        """Remove duplicate attack chains."""
        seen: Set[str] = set()
        unique = []
        for chain in chains:
            # Fingerprint = attack types in order + target services
            fp = "|".join(f"{s.attack_type}@{s.target_service}" for s in chain.steps)
            if fp not in seen:
                seen.add(fp)
                unique.append(chain)
        return unique

    def _generate_fix_recommendations(
        self,
        chains: List[SimulatedChain],
        twin: DigitalTwin,
    ) -> List[Dict[str, Any]]:
        """Generate remediation recommendations that break the most chains."""
        # Count which services appear in the most chains
        service_chain_count: Counter = Counter()
        vuln_chain_count: Counter = Counter()

        for chain in chains:
            services_in_chain = set()
            vulns_in_chain = set()
            for step in chain.steps:
                services_in_chain.add(step.target_service)
                vulns_in_chain.add(step.attack_type)

            for svc in services_in_chain:
                service_chain_count[svc] += 1
            for vuln in vulns_in_chain:
                vuln_chain_count[vuln] += 1

        fixes = []

        # Fix by service (patch most-attacked services)
        for svc_id, count in service_chain_count.most_common(3):
            svc = twin.services.get(svc_id)
            if svc:
                fixes.append({
                    "type": "service_hardening",
                    "target": f"{svc.hostname}:{svc.port}",
                    "chains_broken": count,
                    "recommendation": f"Harden {svc.technology} service — appears in {count} attack chains",
                })

        # Fix by vuln type (patch most-exploited vulnerability classes)
        for vuln_type, count in vuln_chain_count.most_common(3):
            fixes.append({
                "type": "vulnerability_class",
                "vuln_type": vuln_type,
                "chains_broken": count,
                "recommendation": f"Fix {vuln_type} vulnerabilities — exploited in {count} chains",
            })

        fixes.sort(key=lambda f: f["chains_broken"], reverse=True)
        return fixes
