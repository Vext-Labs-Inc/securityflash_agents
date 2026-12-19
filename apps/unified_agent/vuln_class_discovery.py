"""
Vulnerability Class Discovery — Finding NEW categories of vulnerabilities.

Not finding instances of known vuln types. Discovering entirely new classes
that the security industry hasn't named yet — like how prototype pollution
or HTTP request smuggling were once unknown.

How it works:
1. Collects anomalous behaviors that don't match ANY known vuln pattern
2. Clusters similar anomalies across targets by behavior signature
3. When a cluster reaches critical mass (N similar anomalies across M targets):
   - Generates a vulnerability class description
   - Creates detection patterns for the new class
   - Proposes a name and CWE-style categorization
   - Generates an advisory for the security community

This is how VEXT becomes a SOURCE of security knowledge, not just a consumer.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Anomaly data model
# ---------------------------------------------------------------------------

@dataclass
class BehaviorAnomaly:
    """An observed behavior that doesn't match known vulnerability patterns."""
    anomaly_id: str = ""
    endpoint: str = ""
    input_type: str = ""                    # "param", "header", "body", "path"
    input_value: str = ""                   # What was sent
    observed_behavior: str = ""             # What happened (unexpected)
    expected_behavior: str = ""             # What should have happened
    response_status: int = 0
    response_preview: str = ""              # First 500 chars of response
    response_headers: Dict[str, str] = field(default_factory=dict)
    tech_stack: List[str] = field(default_factory=list)
    behavior_hash: str = ""                 # Fingerprint of the anomalous behavior
    severity_estimate: str = "UNKNOWN"
    timestamp: float = 0.0
    run_id: str = ""
    agent_id: str = ""

    def __post_init__(self):
        if not self.anomaly_id:
            self.anomaly_id = f"anom-{uuid.uuid4().hex[:10]}"
        if not self.timestamp:
            self.timestamp = time.time()
        if not self.behavior_hash:
            self.behavior_hash = self._compute_hash()

    def _compute_hash(self) -> str:
        """Compute behavior fingerprint independent of specific target."""
        content = json.dumps({
            "input_type": self.input_type,
            "behavior": self.observed_behavior[:200],
            "status": self.response_status,
            "tech": sorted(self.tech_stack),
        }, sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:16]


@dataclass
class AnomalyCluster:
    """A cluster of similar anomalies that might represent a new vuln class."""
    cluster_id: str = ""
    behavior_hash: str = ""
    anomalies: List[BehaviorAnomaly] = field(default_factory=list)
    distinct_targets: int = 0
    distinct_runs: int = 0
    common_tech_stack: List[str] = field(default_factory=list)
    common_input_pattern: str = ""
    behavior_description: str = ""
    first_seen: float = 0.0
    last_seen: float = 0.0

    def __post_init__(self):
        if not self.cluster_id:
            self.cluster_id = f"clust-{uuid.uuid4().hex[:10]}"


@dataclass
class DiscoveredVulnClass:
    """A newly discovered vulnerability class."""
    class_id: str = ""
    name: str = ""                          # "WebSocket Frame Header Injection"
    description: str = ""                   # What it is
    impact: str = ""                        # What damage it causes
    detection_method: str = ""              # How to find instances
    affected_tech: List[str] = field(default_factory=list)
    affected_components: List[str] = field(default_factory=list)
    root_cause: str = ""                    # Why it exists
    cwe_parent: str = ""                    # Nearest existing CWE
    severity_class: str = ""                # CRITICAL, HIGH, MEDIUM, LOW
    detection_patterns: List[Dict[str, Any]] = field(default_factory=list)
    proof_of_concept: str = ""              # Generic PoC
    remediation: str = ""                   # How to fix
    advisory_md: str = ""                   # Full advisory text
    cluster_id: str = ""                    # Source cluster
    evidence_count: int = 0                 # How many times observed
    distinct_targets: int = 0               # Across how many targets
    confidence: float = 0.0
    discovered_at: float = 0.0

    def __post_init__(self):
        if not self.class_id:
            self.class_id = f"vclass-{uuid.uuid4().hex[:12]}"
        if not self.discovered_at:
            self.discovered_at = time.time()


# ---------------------------------------------------------------------------
# Known patterns (for filtering out known vulns)
# ---------------------------------------------------------------------------

KNOWN_VULN_SIGNATURES: Dict[str, List[str]] = {
    "sqli": ["sql syntax", "mysql", "postgres", "ora-", "sqlite", "unclosed quotation", "quoted string"],
    "xss": ["<script>", "onerror=", "onload=", "javascript:", "alert("],
    "ssrf": ["169.254.169.254", "internal", "localhost", "127.0.0.1"],
    "path_traversal": ["../", "..\\", "/etc/passwd", "root:x:"],
    "command_injection": ["uid=", "gid=", "groups=", "root:"],
    "ssti": ["{{", "}}", "${", "<%"],
    "xxe": ["<!DOCTYPE", "<!ENTITY", "SYSTEM"],
    "deserialization": ["java.io", "ObjectInputStream", "pickle", "unserialize"],
    "information_disclosure": ["stack trace", "traceback", "debug", "phpinfo"],
}


# ---------------------------------------------------------------------------
# Vulnerability Class Discovery Engine
# ---------------------------------------------------------------------------

class VulnClassDiscoveryEngine:
    """
    Discovers new vulnerability classes from anomalous observations.

    When agents encounter behaviors that don't match any known pattern,
    they report anomalies here. The engine clusters similar anomalies
    and, when a pattern emerges across multiple targets, declares a
    new vulnerability class.
    """

    def __init__(self, llm_provider=None):
        self._llm = llm_provider
        self._anomalies: List[BehaviorAnomaly] = []
        self._clusters: Dict[str, AnomalyCluster] = {}
        self._discovered_classes: List[DiscoveredVulnClass] = []

        # Thresholds for declaring a new class
        self._min_anomalies = 5             # Minimum anomalies in cluster
        self._min_distinct_targets = 2      # Minimum distinct targets
        self._min_distinct_runs = 2         # Minimum distinct runs

    def report_anomaly(self, anomaly: BehaviorAnomaly) -> Optional[str]:
        """
        Report an anomalous behavior that doesn't match known patterns.

        Returns cluster_id if the anomaly was added to a cluster, None if
        it was filtered out (matched a known vuln pattern).
        """
        # Filter: skip if this matches a known vuln signature
        if self._matches_known_pattern(anomaly):
            return None

        self._anomalies.append(anomaly)

        # Add to cluster
        cluster = self._clusters.get(anomaly.behavior_hash)
        if not cluster:
            cluster = AnomalyCluster(
                behavior_hash=anomaly.behavior_hash,
                first_seen=anomaly.timestamp,
            )
            self._clusters[anomaly.behavior_hash] = cluster

        cluster.anomalies.append(anomaly)
        cluster.last_seen = anomaly.timestamp
        cluster.distinct_targets = len(set(a.endpoint.split("/")[0] for a in cluster.anomalies))
        cluster.distinct_runs = len(set(a.run_id for a in cluster.anomalies if a.run_id))

        # Update common patterns
        tech_counter = Counter()
        for a in cluster.anomalies:
            for tech in a.tech_stack:
                tech_counter[tech] += 1
        cluster.common_tech_stack = [t for t, c in tech_counter.most_common(5)]

        # Check if cluster is mature enough to declare a new class
        if self._cluster_is_mature(cluster):
            self._maybe_declare_class(cluster)

        return cluster.cluster_id

    def analyze_clusters(self) -> List[Dict[str, Any]]:
        """
        Analyze all clusters and return promising candidates.

        Called periodically to check for emerging patterns.
        """
        candidates = []

        for cluster_id, cluster in self._clusters.items():
            if len(cluster.anomalies) < 3:
                continue

            maturity_score = self._compute_maturity(cluster)

            candidates.append({
                "cluster_id": cluster_id,
                "behavior_hash": cluster.behavior_hash,
                "anomaly_count": len(cluster.anomalies),
                "distinct_targets": cluster.distinct_targets,
                "distinct_runs": cluster.distinct_runs,
                "common_tech": cluster.common_tech_stack,
                "maturity_score": maturity_score,
                "sample_behavior": cluster.anomalies[0].observed_behavior[:200],
                "first_seen": cluster.first_seen,
                "last_seen": cluster.last_seen,
                "status": "mature" if maturity_score > 0.7 else "emerging" if maturity_score > 0.4 else "early",
            })

        candidates.sort(key=lambda c: c["maturity_score"], reverse=True)
        return candidates

    async def declare_vulnerability_class(
        self,
        cluster_id: str,
    ) -> Optional[DiscoveredVulnClass]:
        """
        Formally declare a new vulnerability class from a mature cluster.

        Uses LLM to generate name, description, detection patterns, and advisory.
        """
        cluster = self._clusters.get(cluster_id)
        if not cluster or not self._cluster_is_mature(cluster):
            return None

        # Build context from cluster
        sample_anomalies = cluster.anomalies[:10]
        context = {
            "anomaly_count": len(cluster.anomalies),
            "distinct_targets": cluster.distinct_targets,
            "common_tech": cluster.common_tech_stack,
            "sample_behaviors": [
                {
                    "input": a.input_value[:100],
                    "behavior": a.observed_behavior[:200],
                    "tech_stack": a.tech_stack,
                }
                for a in sample_anomalies
            ],
        }

        # LLM generates class definition
        if self._llm:
            vuln_class = await self._llm_generate_class(context)
        else:
            vuln_class = self._deterministic_generate_class(context, cluster)

        if vuln_class:
            vuln_class.cluster_id = cluster_id
            vuln_class.evidence_count = len(cluster.anomalies)
            vuln_class.distinct_targets = cluster.distinct_targets
            vuln_class.confidence = self._compute_maturity(cluster)
            self._discovered_classes.append(vuln_class)

            logger.info(
                "VulnClassDiscovery: DECLARED new class '%s' — %d anomalies across %d targets",
                vuln_class.name, vuln_class.evidence_count, vuln_class.distinct_targets,
            )

        return vuln_class

    def get_discovered_classes(self) -> List[DiscoveredVulnClass]:
        """Get all discovered vulnerability classes."""
        return sorted(self._discovered_classes, key=lambda c: c.discovered_at, reverse=True)

    def generate_advisory(self, vuln_class: DiscoveredVulnClass) -> str:
        """Generate a CVE-quality security advisory for a discovered class."""
        advisory = f"""# Security Advisory: {vuln_class.name}

## Summary
{vuln_class.description}

## Affected Technology
{', '.join(vuln_class.affected_tech)}

## Impact
{vuln_class.impact}

**Severity**: {vuln_class.severity_class}
**Related CWE**: {vuln_class.cwe_parent}

## Root Cause
{vuln_class.root_cause}

## Detection
{vuln_class.detection_method}

### Detection Patterns
"""
        for pattern in vuln_class.detection_patterns:
            advisory += f"- **{pattern.get('name', 'Pattern')}**: {pattern.get('description', '')}\n"
            if pattern.get('payload'):
                advisory += f"  Payload: `{pattern['payload']}`\n"

        advisory += f"""
## Proof of Concept
{vuln_class.proof_of_concept}

## Remediation
{vuln_class.remediation}

## Evidence
- First observed: {time.strftime('%Y-%m-%d', time.gmtime(vuln_class.discovered_at))}
- Confirmed across {vuln_class.distinct_targets} distinct targets
- {vuln_class.evidence_count} independent observations
- Confidence: {vuln_class.confidence:.0%}

## Discovery
Discovered autonomously by VEXT Security Intelligence Network.
"""
        return advisory

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _matches_known_pattern(self, anomaly: BehaviorAnomaly) -> bool:
        """Check if anomaly matches a known vulnerability pattern."""
        behavior_lower = anomaly.observed_behavior.lower()
        response_lower = anomaly.response_preview.lower()
        combined = behavior_lower + " " + response_lower

        for vuln_type, signatures in KNOWN_VULN_SIGNATURES.items():
            for sig in signatures:
                if sig.lower() in combined:
                    return True
        return False

    def _cluster_is_mature(self, cluster: AnomalyCluster) -> bool:
        """Check if a cluster has enough evidence to declare a class."""
        return (
            len(cluster.anomalies) >= self._min_anomalies
            and cluster.distinct_targets >= self._min_distinct_targets
            and cluster.distinct_runs >= self._min_distinct_runs
        )

    def _compute_maturity(self, cluster: AnomalyCluster) -> float:
        """Compute a maturity score for a cluster (0-1)."""
        score = 0.0

        # Anomaly count (up to 30%)
        score += min(len(cluster.anomalies) / 10, 0.3)

        # Distinct targets (up to 30%)
        score += min(cluster.distinct_targets / 5, 0.3)

        # Distinct runs (up to 20%)
        score += min(cluster.distinct_runs / 3, 0.2)

        # Tech stack consistency (up to 10%)
        if cluster.common_tech_stack:
            tech_consistency = max(
                sum(1 for a in cluster.anomalies if set(cluster.common_tech_stack[:2]) & set(a.tech_stack))
                / len(cluster.anomalies),
                0,
            )
            score += tech_consistency * 0.1

        # Recency (up to 10%)
        if cluster.last_seen:
            age_days = (time.time() - cluster.last_seen) / 86400
            recency = max(0, 1 - age_days / 30)
            score += recency * 0.1

        return min(score, 1.0)

    def _deterministic_generate_class(
        self,
        context: Dict[str, Any],
        cluster: AnomalyCluster,
    ) -> Optional[DiscoveredVulnClass]:
        """Generate a class definition without LLM."""
        if not cluster.anomalies:
            return None

        sample = cluster.anomalies[0]

        # Generate name from behavior
        behavior_words = sample.observed_behavior.split()[:5]
        name = " ".join(w.capitalize() for w in behavior_words if len(w) > 2)
        if not name:
            name = f"Novel Behavior Pattern #{cluster.cluster_id[-6:]}"

        return DiscoveredVulnClass(
            name=name,
            description=sample.observed_behavior,
            impact="Under investigation",
            detection_method=(
                f"Send '{sample.input_value[:50]}' as {sample.input_type} "
                f"and observe for anomalous response pattern"
            ),
            affected_tech=cluster.common_tech_stack,
            root_cause="Under investigation — novel pattern not matching known vulnerability classes",
            cwe_parent="CWE-NVD-noinfo",
            severity_class="MEDIUM",
            detection_patterns=[{
                "name": "Primary detection",
                "description": sample.observed_behavior[:200],
                "payload": sample.input_value[:100],
            }],
            remediation="Investigate the root cause of the anomalous behavior and apply appropriate input validation.",
        )

    async def _llm_generate_class(self, context: Dict[str, Any]) -> Optional[DiscoveredVulnClass]:
        """Use LLM to generate a comprehensive class definition."""
        try:
            prompt = (
                f"Analyze this cluster of anomalous web application behaviors:\n\n"
                f"{json.dumps(context, indent=2)}\n\n"
                f"These behaviors don't match any known vulnerability pattern (SQLi, XSS, SSRF, etc.).\n"
                f"Based on the patterns, generate:\n"
                f"1. A name for this new vulnerability class\n"
                f"2. A technical description of what's happening\n"
                f"3. The likely root cause in the application code\n"
                f"4. The security impact\n"
                f"5. How to detect it\n"
                f"6. How to fix it\n"
                f"7. The nearest existing CWE parent\n\n"
                f"Output as JSON with fields: name, description, root_cause, impact, detection, remediation, cwe_parent"
            )

            response = await self._llm.acomplete(
                system_prompt=(
                    "You are a security researcher discovering a new vulnerability class. "
                    "Be technically precise. Name the class using standard security naming conventions. "
                    "This is a NOVEL discovery — not a variant of known vulnerability types."
                ),
                prompt=prompt,
                temperature=0.3,
                max_tokens=1000,
            )

            # Parse response
            try:
                json_start = response.index("{")
                json_end = response.rindex("}") + 1
                data = json.loads(response[json_start:json_end])
            except (ValueError, json.JSONDecodeError):
                return None

            return DiscoveredVulnClass(
                name=data.get("name", "Unknown"),
                description=data.get("description", ""),
                impact=data.get("impact", ""),
                detection_method=data.get("detection", ""),
                root_cause=data.get("root_cause", ""),
                cwe_parent=data.get("cwe_parent", ""),
                severity_class="HIGH",  # New vuln classes are conservatively rated HIGH
                remediation=data.get("remediation", ""),
            )

        except Exception as exc:
            logger.warning("VulnClassDiscovery: LLM generation failed: %s", exc)
            return None
