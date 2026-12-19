"""
Kill Chain Graph — Maps individual findings into complete compromise paths.

Instead of reporting isolated vulnerabilities, this system chains them into
full attack narratives: SSRF → metadata access → credential theft → admin takeover.

Each node is a validated finding or confirmed behavior. Edges represent
exploitation dependencies ("requires", "enables", "escalates_to").
The graph is built incrementally during a run and synthesized at finalization.

Redis-backed with DB persistence, following technique_graph.py patterns.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

class ChainNodeType(str, Enum):
    """What kind of step this is in the kill chain."""
    INITIAL_ACCESS = "initial_access"        # Entry point (e.g., SQLi, XSS)
    CREDENTIAL_ACCESS = "credential_access"  # Credential theft/extraction
    PRIVILEGE_ESCALATION = "privilege_escalation"
    LATERAL_MOVEMENT = "lateral_movement"    # Pivot to another service/host
    DATA_EXFILTRATION = "data_exfiltration"  # Sensitive data extraction
    PERSISTENCE = "persistence"              # Maintaining access
    IMPACT = "impact"                        # Final damage (RCE, full takeover)
    RECONNAISSANCE = "reconnaissance"        # Information gathering step
    DEFENSE_EVASION = "defense_evasion"      # Bypassing security controls


class EdgeRelation(str, Enum):
    """How one node enables another."""
    REQUIRES = "requires"           # B cannot happen without A
    ENABLES = "enables"             # A makes B possible (but B has alternatives)
    ESCALATES_TO = "escalates_to"   # A leads to higher-impact B
    CHAINS_WITH = "chains_with"     # A + B together create compound impact
    PROVIDES_DATA = "provides_data" # A extracts data needed by B


class ChainStatus(str, Enum):
    """Verification status of a kill chain."""
    HYPOTHESIZED = "hypothesized"   # LLM proposed but not verified
    PARTIAL = "partial"             # Some links verified, others pending
    VERIFIED = "verified"           # Every link in the chain has proof
    DISPROVEN = "disproven"         # At least one critical link failed


@dataclass
class KillChainNode:
    """A single step in a kill chain."""
    node_id: str = ""
    run_id: str = ""
    node_type: str = ""                     # ChainNodeType value
    title: str = ""                         # Human-readable: "SQL Injection on /api/users"
    finding_id: Optional[str] = None        # Links to validated Finding (if exists)
    technique_id: Optional[str] = None      # Links to TechniqueNode (if exists)
    affected_target: str = ""               # URL/endpoint/host
    vulnerability_type: str = ""            # sqli, ssrf, idor, etc.
    evidence_summary: str = ""              # Brief proof description
    mitre_tactic: str = ""                  # MITRE ATT&CK tactic ID
    mitre_technique: str = ""               # MITRE ATT&CK technique ID
    severity: str = ""                      # CRITICAL/HIGH/MEDIUM/LOW
    confidence: float = 0.0                 # 0.0-1.0
    data_obtained: List[str] = field(default_factory=list)  # What this step extracts
    data_required: List[str] = field(default_factory=list)  # What this step needs
    agent_id: str = ""
    created_at: float = 0.0

    def __post_init__(self):
        if not self.node_id:
            self.node_id = f"kcn-{uuid.uuid4().hex[:12]}"
        if not self.created_at:
            self.created_at = time.time()


@dataclass
class KillChainEdge:
    """A dependency between two kill chain nodes."""
    edge_id: str = ""
    run_id: str = ""
    from_node: str = ""                     # node_id of source
    to_node: str = ""                       # node_id of target
    relation: str = ""                      # EdgeRelation value
    data_flow: str = ""                     # What data passes (e.g., "AWS credentials")
    confidence: float = 0.0
    verified: bool = False                  # Has this link been proven?
    verification_evidence: str = ""         # Proof that A actually enables B
    created_at: float = 0.0

    def __post_init__(self):
        if not self.edge_id:
            self.edge_id = f"kce-{uuid.uuid4().hex[:12]}"
        if not self.created_at:
            self.created_at = time.time()


@dataclass
class KillChain:
    """A complete compromise path from initial access to impact."""
    chain_id: str = ""
    run_id: str = ""
    title: str = ""                         # "Full Account Takeover via SSRF Chain"
    narrative_md: str = ""                  # Full attack narrative in markdown
    node_ids: List[str] = field(default_factory=list)  # Ordered sequence
    edge_ids: List[str] = field(default_factory=list)
    entry_point: str = ""                   # First node_id
    terminal_impact: str = ""               # Last node_id
    max_severity: str = ""                  # Highest severity in chain
    chain_severity: str = ""                # Overall chain severity (often higher than individual)
    status: str = "hypothesized"            # ChainStatus value
    mitre_tactics: List[str] = field(default_factory=list)  # All ATT&CK tactics traversed
    total_confidence: float = 0.0           # Product of edge confidences
    blast_radius: str = ""                  # What's compromised at chain end
    remediation_priority: int = 0           # 1-10 (10 = fix immediately)
    remediation_md: str = ""                # Specific fix recommendations
    created_at: float = 0.0

    def __post_init__(self):
        if not self.chain_id:
            self.chain_id = f"kc-{uuid.uuid4().hex[:12]}"
        if not self.created_at:
            self.created_at = time.time()


# ---------------------------------------------------------------------------
# MITRE ATT&CK Mapping
# ---------------------------------------------------------------------------

VULN_TO_MITRE: Dict[str, Tuple[str, str]] = {
    # (tactic, technique)
    "sqli": ("TA0001", "T1190"),            # Initial Access / Exploit Public-Facing App
    "xss_reflected": ("TA0001", "T1189"),   # Initial Access / Drive-by Compromise
    "xss_stored": ("TA0001", "T1189"),
    "ssrf": ("TA0008", "T1210"),            # Lateral Movement / Exploitation of Remote Services
    "idor": ("TA0006", "T1078"),            # Credential Access / Valid Accounts
    "auth_bypass": ("TA0005", "T1548"),     # Privilege Escalation / Abuse Elevation
    "rce": ("TA0002", "T1059"),             # Execution / Command Scripting
    "command_injection": ("TA0002", "T1059"),
    "path_traversal": ("TA0009", "T1005"),  # Collection / Data from Local System
    "file_upload": ("TA0002", "T1059"),     # Execution
    "ssti": ("TA0002", "T1059"),            # Execution
    "xxe": ("TA0009", "T1005"),             # Collection
    "deserialization": ("TA0002", "T1059"), # Execution
    "jwt_bypass": ("TA0006", "T1528"),      # Credential Access / Steal App Access Token
    "credential_exposure": ("TA0006", "T1552"), # Credential Access / Unsecured Credentials
    "open_redirect": ("TA0001", "T1566"),   # Initial Access / Phishing
    "csrf": ("TA0002", "T1204"),            # Execution / User Execution
    "nosql_injection": ("TA0001", "T1190"),
    "privilege_escalation": ("TA0004", "T1548"),
    "information_disclosure": ("TA0007", "T1087"), # Discovery / Account Discovery
}

# Which vuln types can provide data to other steps
VULN_DATA_OUTPUTS: Dict[str, List[str]] = {
    "sqli": ["database_records", "credentials", "api_keys", "user_data", "schema_info"],
    "ssrf": ["internal_responses", "cloud_metadata", "iam_credentials", "internal_services"],
    "idor": ["user_records", "admin_data", "private_files"],
    "path_traversal": ["source_code", "config_files", "credentials", "env_vars"],
    "credential_exposure": ["passwords", "api_keys", "tokens", "secrets"],
    "xss_stored": ["session_tokens", "cookies", "user_input"],
    "jwt_bypass": ["auth_tokens", "user_sessions", "admin_access"],
    "xxe": ["file_contents", "internal_responses", "source_code"],
    "ssti": ["source_code", "env_vars", "shell_access"],
    "command_injection": ["shell_access", "file_contents", "network_access"],
    "rce": ["full_system_access", "shell_access", "network_access"],
    "information_disclosure": ["tech_stack", "internal_paths", "debug_info", "user_data"],
    "auth_bypass": ["admin_access", "privileged_sessions", "protected_endpoints"],
}

# Which vuln types need data from other steps to be exploitable
VULN_DATA_INPUTS: Dict[str, List[str]] = {
    "privilege_escalation": ["user_sessions", "auth_tokens", "admin_access"],
    "idor": ["user_ids", "session_tokens"],
    "csrf": ["session_tokens", "auth_tokens"],
    "ssrf": ["internal_paths", "internal_services"],
}

# Severity escalation: when two vuln types chain, what's the combined severity
CHAIN_SEVERITY_ESCALATION: Dict[Tuple[str, str], str] = {
    ("ssrf", "credential_exposure"): "CRITICAL",
    ("sqli", "credential_exposure"): "CRITICAL",
    ("sqli", "rce"): "CRITICAL",
    ("idor", "privilege_escalation"): "CRITICAL",
    ("auth_bypass", "rce"): "CRITICAL",
    ("xss_stored", "auth_bypass"): "HIGH",
    ("path_traversal", "credential_exposure"): "CRITICAL",
    ("information_disclosure", "auth_bypass"): "HIGH",
    ("ssrf", "rce"): "CRITICAL",
    ("jwt_bypass", "privilege_escalation"): "CRITICAL",
    ("xxe", "credential_exposure"): "CRITICAL",
    ("ssti", "rce"): "CRITICAL",
    ("credential_exposure", "privilege_escalation"): "CRITICAL",
}


# ---------------------------------------------------------------------------
# Kill Chain Graph (Redis-backed, DB-persistent)
# ---------------------------------------------------------------------------

class KillChainGraph:
    """
    Builds and queries kill chain graphs for a single run.

    Stores nodes (findings/behaviors) and edges (dependencies) in Redis
    for real-time agent access, with DB persistence at finalization.
    """

    def __init__(self, redis_client=None, run_id: str = ""):
        self._redis = redis_client
        self._run_id = run_id
        self._local_nodes: Dict[str, KillChainNode] = {}
        self._local_edges: Dict[str, KillChainEdge] = {}
        self._chains: Dict[str, KillChain] = {}
        # Adjacency for fast traversal
        self._forward: Dict[str, Set[str]] = {}   # node_id → set of successor node_ids
        self._backward: Dict[str, Set[str]] = {}   # node_id → set of predecessor node_ids

    # -----------------------------------------------------------------------
    # Node management
    # -----------------------------------------------------------------------

    def add_node(self, node: KillChainNode) -> str:
        """Add a kill chain node (finding or behavior)."""
        node.run_id = self._run_id
        self._local_nodes[node.node_id] = node

        # Auto-populate MITRE mapping
        if not node.mitre_tactic and node.vulnerability_type in VULN_TO_MITRE:
            node.mitre_tactic, node.mitre_technique = VULN_TO_MITRE[node.vulnerability_type]

        # Auto-populate data flows
        if not node.data_obtained and node.vulnerability_type in VULN_DATA_OUTPUTS:
            node.data_obtained = VULN_DATA_OUTPUTS[node.vulnerability_type]
        if not node.data_required and node.vulnerability_type in VULN_DATA_INPUTS:
            node.data_required = VULN_DATA_INPUTS[node.vulnerability_type]

        # Persist to Redis
        self._redis_set_node(node)

        logger.info(
            "KillChainGraph: added node %s [%s] %s on %s",
            node.node_id, node.node_type, node.vulnerability_type, node.affected_target,
        )
        return node.node_id

    def add_node_from_finding(
        self,
        finding_id: str,
        title: str,
        affected_target: str,
        vulnerability_type: str,
        severity: str,
        evidence_summary: str = "",
        agent_id: str = "",
        confidence: float = 0.8,
    ) -> str:
        """Create a KillChainNode from a validated finding."""
        node_type = self._infer_node_type(vulnerability_type)
        node = KillChainNode(
            run_id=self._run_id,
            node_type=node_type,
            title=title,
            finding_id=finding_id,
            affected_target=affected_target,
            vulnerability_type=vulnerability_type,
            evidence_summary=evidence_summary,
            severity=severity,
            confidence=confidence,
            agent_id=agent_id,
        )
        return self.add_node(node)

    def get_node(self, node_id: str) -> Optional[KillChainNode]:
        """Get a node by ID (local cache first, then Redis)."""
        if node_id in self._local_nodes:
            return self._local_nodes[node_id]
        return self._redis_get_node(node_id)

    def get_all_nodes(self) -> List[KillChainNode]:
        """Return all nodes in the graph."""
        return list(self._local_nodes.values())

    def get_nodes_by_type(self, node_type: str) -> List[KillChainNode]:
        """Get all nodes of a specific type."""
        return [n for n in self._local_nodes.values() if n.node_type == node_type]

    def get_nodes_by_target(self, target: str) -> List[KillChainNode]:
        """Get all nodes affecting a specific target."""
        return [n for n in self._local_nodes.values() if target in n.affected_target]

    # -----------------------------------------------------------------------
    # Edge management
    # -----------------------------------------------------------------------

    def add_edge(
        self,
        from_node: str,
        to_node: str,
        relation: str = EdgeRelation.ENABLES,
        data_flow: str = "",
        confidence: float = 0.7,
        verified: bool = False,
        verification_evidence: str = "",
    ) -> str:
        """Add a dependency edge between two nodes."""
        edge = KillChainEdge(
            run_id=self._run_id,
            from_node=from_node,
            to_node=to_node,
            relation=relation,
            data_flow=data_flow,
            confidence=confidence,
            verified=verified,
            verification_evidence=verification_evidence,
        )
        self._local_edges[edge.edge_id] = edge

        # Update adjacency
        self._forward.setdefault(from_node, set()).add(to_node)
        self._backward.setdefault(to_node, set()).add(from_node)

        # Persist to Redis
        self._redis_set_edge(edge)

        logger.info(
            "KillChainGraph: edge %s → %s [%s] data=%s",
            from_node, to_node, relation, data_flow,
        )
        return edge.edge_id

    def get_edges_from(self, node_id: str) -> List[KillChainEdge]:
        """Get all outgoing edges from a node."""
        successors = self._forward.get(node_id, set())
        return [
            e for e in self._local_edges.values()
            if e.from_node == node_id and e.to_node in successors
        ]

    def get_edges_to(self, node_id: str) -> List[KillChainEdge]:
        """Get all incoming edges to a node."""
        return [e for e in self._local_edges.values() if e.to_node == node_id]

    # -----------------------------------------------------------------------
    # Chain discovery — the core algorithm
    # -----------------------------------------------------------------------

    def discover_chains(self, min_length: int = 2, max_length: int = 10) -> List[KillChain]:
        """
        Discover all possible kill chains in the current graph.

        Uses DFS from initial_access/reconnaissance nodes to find all paths
        that end at high-impact nodes (data_exfiltration, impact, etc.).
        Returns chains sorted by severity and confidence.
        """
        entry_types = {
            ChainNodeType.INITIAL_ACCESS,
            ChainNodeType.RECONNAISSANCE,
        }
        terminal_types = {
            ChainNodeType.DATA_EXFILTRATION,
            ChainNodeType.IMPACT,
            ChainNodeType.PERSISTENCE,
            ChainNodeType.PRIVILEGE_ESCALATION,
        }

        entry_nodes = [
            n for n in self._local_nodes.values()
            if n.node_type in entry_types
        ]
        terminal_node_ids = {
            n.node_id for n in self._local_nodes.values()
            if n.node_type in terminal_types
        }

        discovered: List[KillChain] = []

        for entry in entry_nodes:
            paths = self._dfs_all_paths(
                entry.node_id, terminal_node_ids, max_length,
            )
            for path in paths:
                if len(path) >= min_length:
                    chain = self._build_chain_from_path(path)
                    if chain:
                        discovered.append(chain)

        # Sort by chain severity then confidence
        severity_rank = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1, "INFO": 0}
        discovered.sort(
            key=lambda c: (severity_rank.get(c.chain_severity, 0), c.total_confidence),
            reverse=True,
        )

        # Deduplicate chains with identical node sets
        seen_sets: Set[frozenset] = set()
        unique: List[KillChain] = []
        for chain in discovered:
            node_set = frozenset(chain.node_ids)
            if node_set not in seen_sets:
                seen_sets.add(node_set)
                unique.append(chain)
                self._chains[chain.chain_id] = chain

        logger.info("KillChainGraph: discovered %d unique chains from %d paths", len(unique), len(discovered))
        return unique

    def auto_link_findings(self) -> int:
        """
        Automatically discover edges between nodes based on data flow analysis.

        If node A outputs "credentials" and node B requires "credentials",
        and they're on related targets, create an edge A → B.

        Returns number of edges created.
        """
        edges_created = 0
        nodes = list(self._local_nodes.values())

        for producer in nodes:
            if not producer.data_obtained:
                continue
            for consumer in nodes:
                if producer.node_id == consumer.node_id:
                    continue
                if not consumer.data_required:
                    continue

                # Check data flow compatibility
                shared_data = set(producer.data_obtained) & set(consumer.data_required)
                if not shared_data:
                    continue

                # Check we haven't already linked these
                existing = self._forward.get(producer.node_id, set())
                if consumer.node_id in existing:
                    continue

                # Check target relationship (same domain or related services)
                if not self._targets_related(producer.affected_target, consumer.affected_target):
                    continue

                # Create the edge
                data_desc = ", ".join(sorted(shared_data))
                self.add_edge(
                    from_node=producer.node_id,
                    to_node=consumer.node_id,
                    relation=EdgeRelation.PROVIDES_DATA,
                    data_flow=data_desc,
                    confidence=0.6,  # Auto-linked = lower confidence until verified
                )
                edges_created += 1

        # Also link based on severity escalation patterns
        for i, a in enumerate(nodes):
            for b in nodes[i + 1:]:
                key = (a.vulnerability_type, b.vulnerability_type)
                rev_key = (b.vulnerability_type, a.vulnerability_type)

                if key in CHAIN_SEVERITY_ESCALATION:
                    existing = self._forward.get(a.node_id, set())
                    if b.node_id not in existing:
                        self.add_edge(
                            from_node=a.node_id,
                            to_node=b.node_id,
                            relation=EdgeRelation.ESCALATES_TO,
                            confidence=0.5,
                        )
                        edges_created += 1
                elif rev_key in CHAIN_SEVERITY_ESCALATION:
                    existing = self._forward.get(b.node_id, set())
                    if a.node_id not in existing:
                        self.add_edge(
                            from_node=b.node_id,
                            to_node=a.node_id,
                            relation=EdgeRelation.ESCALATES_TO,
                            confidence=0.5,
                        )
                        edges_created += 1

        logger.info("KillChainGraph: auto-linked %d edges", edges_created)
        return edges_created

    # -----------------------------------------------------------------------
    # Hypothesis generation — propose chains that MIGHT exist
    # -----------------------------------------------------------------------

    def generate_hypothetical_chains(self) -> List[Dict[str, Any]]:
        """
        Based on current nodes, hypothesize chains that COULD exist
        if certain intermediate steps are discovered.

        Returns hypotheses that agents should investigate.
        """
        hypotheses = []
        nodes = list(self._local_nodes.values())

        for producer in nodes:
            if not producer.data_obtained:
                continue

            # What could this data enable?
            for data_type in producer.data_obtained:
                potential_next = self._what_exploits_this_data(data_type)
                for vuln_type, description in potential_next:
                    # Check if we already have this type of node
                    existing = [
                        n for n in nodes
                        if n.vulnerability_type == vuln_type
                        and self._targets_related(n.affected_target, producer.affected_target)
                    ]
                    if existing:
                        continue  # Already found — chain discovery will handle it

                    hypotheses.append({
                        "hypothesis_id": f"hyp-{uuid.uuid4().hex[:8]}",
                        "source_node": producer.node_id,
                        "source_finding": producer.title,
                        "data_available": data_type,
                        "predicted_vuln_type": vuln_type,
                        "investigation_prompt": description,
                        "target_hint": producer.affected_target,
                        "priority": self._hypothesis_priority(producer.severity, vuln_type),
                    })

        # Sort by priority
        hypotheses.sort(key=lambda h: h["priority"], reverse=True)
        return hypotheses[:20]  # Cap at 20 most promising

    # -----------------------------------------------------------------------
    # Serialization for LLM consumption
    # -----------------------------------------------------------------------

    def format_chains_for_prompt(self, max_chars: int = 4000) -> str:
        """Format discovered chains for injection into agent LLM prompt."""
        chains = list(self._chains.values())
        if not chains:
            return ""

        lines = ["=== KILL CHAINS DISCOVERED ==="]
        chars = len(lines[0])

        for chain in chains[:5]:  # Top 5 chains
            header = f"\n## {chain.title} [{chain.chain_severity}] (confidence: {chain.total_confidence:.0%})"
            if chars + len(header) > max_chars:
                break
            lines.append(header)
            chars += len(header)

            # Show the path
            for i, nid in enumerate(chain.node_ids):
                node = self._local_nodes.get(nid)
                if not node:
                    continue
                prefix = "  → " if i > 0 else "  ⬤ "
                step = f"{prefix}{node.title} [{node.vulnerability_type}] on {node.affected_target}"
                if chars + len(step) > max_chars:
                    break
                lines.append(step)
                chars += len(step)

            if chain.blast_radius:
                br = f"  IMPACT: {chain.blast_radius}"
                lines.append(br)
                chars += len(br)

        return "\n".join(lines)

    def format_hypotheses_for_prompt(self, max_chars: int = 2000) -> str:
        """Format hypothetical chains for agent investigation."""
        hyps = self.generate_hypothetical_chains()
        if not hyps:
            return ""

        lines = ["=== KILL CHAIN HYPOTHESES (investigate these) ==="]
        chars = len(lines[0])

        for h in hyps[:10]:
            line = (
                f"\n- From: {h['source_finding']} → data: {h['data_available']} "
                f"→ possible: {h['predicted_vuln_type']}\n"
                f"  ACTION: {h['investigation_prompt']}"
            )
            if chars + len(line) > max_chars:
                break
            lines.append(line)
            chars += len(line)

        return "\n".join(lines)

    def get_stats(self) -> Dict[str, Any]:
        """Summary statistics for the kill chain graph."""
        return {
            "total_nodes": len(self._local_nodes),
            "total_edges": len(self._local_edges),
            "total_chains": len(self._chains),
            "verified_chains": sum(1 for c in self._chains.values() if c.status == ChainStatus.VERIFIED),
            "node_types": {
                t: sum(1 for n in self._local_nodes.values() if n.node_type == t)
                for t in set(n.node_type for n in self._local_nodes.values())
            },
            "max_chain_length": max((len(c.node_ids) for c in self._chains.values()), default=0),
            "critical_chains": sum(1 for c in self._chains.values() if c.chain_severity == "CRITICAL"),
        }

    # -----------------------------------------------------------------------
    # Export for DB persistence
    # -----------------------------------------------------------------------

    def export_for_db(self) -> Dict[str, Any]:
        """Export entire graph for database persistence at run finalization."""
        return {
            "run_id": self._run_id,
            "nodes": [asdict(n) for n in self._local_nodes.values()],
            "edges": [asdict(e) for e in self._local_edges.values()],
            "chains": [asdict(c) for c in self._chains.values()],
            "stats": self.get_stats(),
        }

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _dfs_all_paths(
        self,
        start: str,
        terminals: Set[str],
        max_length: int,
    ) -> List[List[str]]:
        """Find all paths from start to any terminal node."""
        paths: List[List[str]] = []
        stack: List[Tuple[str, List[str]]] = [(start, [start])]

        while stack:
            current, path = stack.pop()

            if current in terminals and len(path) > 1:
                paths.append(list(path))
                # Don't stop — there might be longer chains through this node

            if len(path) >= max_length:
                continue

            for successor in self._forward.get(current, set()):
                if successor not in path:  # Prevent cycles
                    stack.append((successor, path + [successor]))

        return paths

    def _build_chain_from_path(self, path: List[str]) -> Optional[KillChain]:
        """Build a KillChain object from a node path."""
        nodes = [self._local_nodes.get(nid) for nid in path]
        if not all(nodes):
            return None

        # Collect edges along the path
        edge_ids = []
        total_conf = 1.0
        for i in range(len(path) - 1):
            edges = [
                e for e in self._local_edges.values()
                if e.from_node == path[i] and e.to_node == path[i + 1]
            ]
            if edges:
                edge_ids.append(edges[0].edge_id)
                total_conf *= edges[0].confidence

        # Determine chain severity (highest individual OR escalated)
        severity_rank = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1, "INFO": 0}
        max_sev = max(nodes, key=lambda n: severity_rank.get(n.severity, 0))
        chain_sev = max_sev.severity

        # Check for severity escalation from chaining
        for i in range(len(nodes) - 1):
            pair = (nodes[i].vulnerability_type, nodes[i + 1].vulnerability_type)
            if pair in CHAIN_SEVERITY_ESCALATION:
                escalated = CHAIN_SEVERITY_ESCALATION[pair]
                if severity_rank.get(escalated, 0) > severity_rank.get(chain_sev, 0):
                    chain_sev = escalated

        # Determine status
        all_have_findings = all(n.finding_id for n in nodes)
        all_edges_verified = all(
            e.verified for e in self._local_edges.values()
            if e.edge_id in edge_ids
        )

        if all_have_findings and all_edges_verified:
            status = ChainStatus.VERIFIED
        elif any(n.finding_id for n in nodes):
            status = ChainStatus.PARTIAL
        else:
            status = ChainStatus.HYPOTHESIZED

        # Build title
        entry = nodes[0]
        terminal = nodes[-1]
        title = f"{entry.vulnerability_type.upper()} → {terminal.node_type.replace('_', ' ').title()} via {len(nodes)}-step chain"

        # Collect MITRE tactics
        tactics = list(dict.fromkeys(n.mitre_tactic for n in nodes if n.mitre_tactic))

        # Remediation priority: verified critical chains = 10
        priority = severity_rank.get(chain_sev, 0) * 2
        if status == ChainStatus.VERIFIED:
            priority = min(priority + 2, 10)

        return KillChain(
            run_id=self._run_id,
            title=title,
            node_ids=path,
            edge_ids=edge_ids,
            entry_point=path[0],
            terminal_impact=path[-1],
            max_severity=max_sev.severity,
            chain_severity=chain_sev,
            status=status,
            mitre_tactics=tactics,
            total_confidence=total_conf,
            blast_radius=terminal.title,
            remediation_priority=priority,
        )

    def _infer_node_type(self, vulnerability_type: str) -> str:
        """Infer ChainNodeType from vulnerability type."""
        mapping = {
            "sqli": ChainNodeType.INITIAL_ACCESS,
            "xss_reflected": ChainNodeType.INITIAL_ACCESS,
            "xss_stored": ChainNodeType.INITIAL_ACCESS,
            "nosql_injection": ChainNodeType.INITIAL_ACCESS,
            "command_injection": ChainNodeType.IMPACT,
            "rce": ChainNodeType.IMPACT,
            "ssrf": ChainNodeType.LATERAL_MOVEMENT,
            "idor": ChainNodeType.DATA_EXFILTRATION,
            "path_traversal": ChainNodeType.DATA_EXFILTRATION,
            "auth_bypass": ChainNodeType.PRIVILEGE_ESCALATION,
            "privilege_escalation": ChainNodeType.PRIVILEGE_ESCALATION,
            "credential_exposure": ChainNodeType.CREDENTIAL_ACCESS,
            "jwt_bypass": ChainNodeType.CREDENTIAL_ACCESS,
            "information_disclosure": ChainNodeType.RECONNAISSANCE,
            "file_upload": ChainNodeType.INITIAL_ACCESS,
            "ssti": ChainNodeType.IMPACT,
            "xxe": ChainNodeType.DATA_EXFILTRATION,
            "deserialization": ChainNodeType.IMPACT,
            "open_redirect": ChainNodeType.INITIAL_ACCESS,
            "csrf": ChainNodeType.INITIAL_ACCESS,
        }
        return mapping.get(vulnerability_type, ChainNodeType.INITIAL_ACCESS)

    def _targets_related(self, target_a: str, target_b: str) -> bool:
        """Check if two targets are related (same domain/service)."""
        if not target_a or not target_b:
            return True  # Be permissive if we don't know

        # Same string
        if target_a == target_b:
            return True

        # Extract domain from URL-like strings
        def _domain(t: str) -> str:
            t = t.split("://", 1)[-1]  # Remove scheme
            t = t.split("/", 1)[0]     # Remove path
            t = t.split(":")[0]         # Remove port
            return t.lower()

        return _domain(target_a) == _domain(target_b)

    def _what_exploits_this_data(self, data_type: str) -> List[Tuple[str, str]]:
        """Given a data type, what vulnerabilities could exploit it?"""
        exploitation_map: Dict[str, List[Tuple[str, str]]] = {
            "credentials": [
                ("auth_bypass", "Try extracted credentials on login endpoints and admin panels"),
                ("privilege_escalation", "Use credentials to access higher-privilege accounts"),
            ],
            "api_keys": [
                ("ssrf", "Use API keys to access internal services"),
                ("privilege_escalation", "API keys may grant elevated access"),
            ],
            "iam_credentials": [
                ("privilege_escalation", "Use IAM credentials to escalate AWS permissions"),
                ("data_exfiltration", "Access S3 buckets and other cloud resources with IAM creds"),
            ],
            "session_tokens": [
                ("auth_bypass", "Hijack user sessions with stolen tokens"),
                ("privilege_escalation", "Check if stolen session has admin privileges"),
            ],
            "source_code": [
                ("credential_exposure", "Search source code for hardcoded secrets and API keys"),
                ("sqli", "Analyze source code for SQL injection patterns"),
                ("command_injection", "Find unsafe exec/system calls in source"),
            ],
            "internal_services": [
                ("ssrf", "Probe discovered internal services for vulnerabilities"),
                ("command_injection", "Internal services may lack input validation"),
            ],
            "cloud_metadata": [
                ("credential_exposure", "Extract IAM role credentials from metadata"),
            ],
            "internal_responses": [
                ("information_disclosure", "Analyze internal responses for sensitive data leaks"),
                ("ssrf", "Chain SSRF to reach more internal services"),
            ],
            "config_files": [
                ("credential_exposure", "Extract database passwords, API keys from config"),
            ],
            "env_vars": [
                ("credential_exposure", "Extract secrets from environment variables"),
            ],
            "shell_access": [
                ("data_exfiltration", "Exfiltrate sensitive data from filesystem"),
                ("persistence", "Establish persistent backdoor access"),
            ],
            "admin_access": [
                ("data_exfiltration", "Export all user data via admin interface"),
                ("rce", "Admin panels often have code execution features"),
            ],
            "database_records": [
                ("credential_exposure", "Extract user credentials from database dumps"),
                ("information_disclosure", "Analyze database for sensitive PII"),
            ],
            "user_data": [
                ("information_disclosure", "Analyze extracted user data for PII exposure"),
            ],
            "debug_info": [
                ("information_disclosure", "Leverage debug info to find hidden endpoints"),
                ("sqli", "Use stack traces to understand backend query structure"),
            ],
            "internal_paths": [
                ("path_traversal", "Use discovered paths to access sensitive files"),
                ("ssrf", "Target discovered internal paths via SSRF"),
            ],
            "schema_info": [
                ("sqli", "Use schema knowledge for targeted data extraction"),
            ],
        }
        return exploitation_map.get(data_type, [])

    def _hypothesis_priority(self, source_severity: str, target_vuln_type: str) -> int:
        """Calculate priority for a chain hypothesis."""
        severity_score = {"CRITICAL": 10, "HIGH": 8, "MEDIUM": 5, "LOW": 2, "INFO": 1}
        impact_score = {
            "rce": 10, "privilege_escalation": 9, "auth_bypass": 8,
            "credential_exposure": 8, "data_exfiltration": 7,
            "command_injection": 10, "ssrf": 6, "sqli": 7,
        }
        return (
            severity_score.get(source_severity, 1)
            + impact_score.get(target_vuln_type, 3)
        )

    # -----------------------------------------------------------------------
    # Redis persistence
    # -----------------------------------------------------------------------

    def _rkey(self, *parts: str) -> str:
        return f"kc:{self._run_id}:{':'.join(parts)}"

    def _redis_set_node(self, node: KillChainNode) -> None:
        if not self._redis:
            return
        try:
            data = asdict(node)
            data["data_obtained"] = json.dumps(data["data_obtained"])
            data["data_required"] = json.dumps(data["data_required"])
            self._redis.hset(self._rkey("nodes", node.node_id), mapping={
                k: str(v) for k, v in data.items()
            })
            # Index by target
            self._redis.sadd(self._rkey("by_target", node.affected_target), node.node_id)
            # Index by type
            self._redis.sadd(self._rkey("by_type", node.node_type), node.node_id)
        except Exception as exc:
            logger.warning("KillChainGraph: Redis set node failed: %s", exc)

    def _redis_get_node(self, node_id: str) -> Optional[KillChainNode]:
        if not self._redis:
            return None
        try:
            data = self._redis.hgetall(self._rkey("nodes", node_id))
            if not data:
                return None
            # Decode bytes
            decoded = {k.decode() if isinstance(k, bytes) else k: v.decode() if isinstance(v, bytes) else v for k, v in data.items()}
            decoded["data_obtained"] = json.loads(decoded.get("data_obtained", "[]"))
            decoded["data_required"] = json.loads(decoded.get("data_required", "[]"))
            decoded["confidence"] = float(decoded.get("confidence", 0))
            decoded["created_at"] = float(decoded.get("created_at", 0))
            node = KillChainNode(**{k: v for k, v in decoded.items() if k in KillChainNode.__dataclass_fields__})
            self._local_nodes[node_id] = node
            return node
        except Exception as exc:
            logger.warning("KillChainGraph: Redis get node failed: %s", exc)
            return None

    def _redis_set_edge(self, edge: KillChainEdge) -> None:
        if not self._redis:
            return
        try:
            self._redis.hset(self._rkey("edges", edge.edge_id), mapping={
                k: str(v) for k, v in asdict(edge).items()
            })
            self._redis.sadd(self._rkey("fwd", edge.from_node), f"{edge.to_node}:{edge.edge_id}")
            self._redis.sadd(self._rkey("bwd", edge.to_node), f"{edge.from_node}:{edge.edge_id}")
        except Exception as exc:
            logger.warning("KillChainGraph: Redis set edge failed: %s", exc)
