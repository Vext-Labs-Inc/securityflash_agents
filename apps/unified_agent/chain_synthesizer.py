"""
Chain Synthesizer — LLM-powered kill chain analysis and narrative generation.

Takes the KillChainGraph's discovered chains and uses an LLM to:
1. Generate human-readable attack narratives
2. Assess real-world impact and blast radius
3. Propose remediation strategies prioritized by chain severity
4. Identify missing links that agents should investigate
5. Map chains to compliance frameworks (PCI-DSS, SOC2, HIPAA)

This is the intelligence layer on top of the graph — turning data into insight.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from apps.unified_agent.kill_chain_graph import (
    KillChain,
    KillChainGraph,
    KillChainNode,
    ChainStatus,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Compliance framework mappings
# ---------------------------------------------------------------------------

MITRE_TO_COMPLIANCE: Dict[str, Dict[str, List[str]]] = {
    "TA0001": {  # Initial Access
        "PCI-DSS": ["6.5.1 (Injection)", "6.5.7 (XSS)", "6.6 (WAF/Code Review)"],
        "SOC2": ["CC6.1 (Logical Access)", "CC7.1 (System Monitoring)"],
        "HIPAA": ["164.312(a)(1) (Access Control)"],
        "NIS2": ["Art. 21(2)(d) (Supply Chain Security)"],
    },
    "TA0002": {  # Execution
        "PCI-DSS": ["6.5.1 (Injection)", "6.5.2 (Buffer Overflow)"],
        "SOC2": ["CC6.1 (Logical Access)", "CC8.1 (Change Management)"],
        "HIPAA": ["164.312(a)(1) (Access Control)", "164.312(c)(1) (Integrity)"],
    },
    "TA0004": {  # Privilege Escalation
        "PCI-DSS": ["7.1 (Least Privilege)", "7.2 (Access Control Systems)"],
        "SOC2": ["CC6.1 (Logical Access)", "CC6.3 (Role-Based Access)"],
        "HIPAA": ["164.312(a)(1) (Access Control)"],
    },
    "TA0005": {  # Defense Evasion
        "PCI-DSS": ["10.1 (Audit Trails)", "11.5 (Change Detection)"],
        "SOC2": ["CC7.2 (Anomaly Detection)"],
    },
    "TA0006": {  # Credential Access
        "PCI-DSS": ["8.1 (User ID Management)", "8.2 (Authentication Methods)"],
        "SOC2": ["CC6.1 (Logical Access)", "CC6.2 (Authentication)"],
        "HIPAA": ["164.312(d) (Authentication)"],
    },
    "TA0007": {  # Discovery
        "PCI-DSS": ["11.1 (Wireless Testing)", "11.2 (Vulnerability Scanning)"],
        "SOC2": ["CC7.1 (System Monitoring)"],
    },
    "TA0008": {  # Lateral Movement
        "PCI-DSS": ["1.2 (Network Segmentation)", "1.3 (DMZ Requirements)"],
        "SOC2": ["CC6.6 (System Boundaries)"],
        "HIPAA": ["164.312(e)(1) (Transmission Security)"],
    },
    "TA0009": {  # Collection / Exfiltration
        "PCI-DSS": ["3.4 (Render PAN Unreadable)", "4.1 (Encryption in Transit)"],
        "SOC2": ["CC6.7 (Data Protection)", "CC9.1 (Risk Mitigation)"],
        "HIPAA": ["164.312(a)(2)(iv) (Encryption)", "164.312(e)(2)(ii) (Encryption)"],
    },
}

CWE_MAP: Dict[str, str] = {
    "sqli": "CWE-89",
    "xss_reflected": "CWE-79",
    "xss_stored": "CWE-79",
    "nosql_injection": "CWE-943",
    "command_injection": "CWE-78",
    "rce": "CWE-94",
    "ssrf": "CWE-918",
    "idor": "CWE-639",
    "path_traversal": "CWE-22",
    "auth_bypass": "CWE-287",
    "privilege_escalation": "CWE-269",
    "credential_exposure": "CWE-798",
    "jwt_bypass": "CWE-345",
    "information_disclosure": "CWE-200",
    "file_upload": "CWE-434",
    "ssti": "CWE-1336",
    "xxe": "CWE-611",
    "deserialization": "CWE-502",
    "open_redirect": "CWE-601",
    "csrf": "CWE-352",
}


# ---------------------------------------------------------------------------
# Synthesis prompts
# ---------------------------------------------------------------------------

CHAIN_NARRATIVE_SYSTEM_PROMPT = """You are an elite penetration tester writing a technical report.
Given a sequence of validated vulnerabilities that form a kill chain, write a compelling
attack narrative that explains:

1. How an attacker would discover and exploit each step
2. What data or access flows between steps
3. The cumulative impact at each stage
4. The final blast radius — what is fully compromised

Write in present tense. Be specific about payloads, endpoints, and data.
This is for a technical audience (security engineers, CISOs).
Do NOT speculate — only describe what was actually proven by the findings.

Format as markdown with ## headers for each step."""

CHAIN_REMEDIATION_SYSTEM_PROMPT = """You are a security architect reviewing a validated kill chain.
For each step in the chain, provide:

1. **Root Cause** — Why this vulnerability exists
2. **Immediate Fix** — What to patch/configure right now
3. **Architecture Fix** — What to redesign to prevent this class of issue
4. **Chain-Breaking Priority** — Which single fix would break the ENTIRE chain

Focus on the chain-breaking fix: which one remediation breaks the most chains?
Be specific: name the exact endpoint, parameter, or configuration to change.

Format as markdown."""

HYPOTHESIS_INVESTIGATION_PROMPT = """You are directing a team of autonomous security testing agents.
Based on the kill chain graph, these hypothetical chains MIGHT exist but haven't been verified.
For each hypothesis, provide:

1. Specific test to run (exact endpoint, payload, expected response)
2. What success looks like (how the agent knows the chain link works)
3. Priority (1-10) based on potential impact

Be extremely specific — the agents will execute your instructions literally."""


# ---------------------------------------------------------------------------
# Chain Synthesizer
# ---------------------------------------------------------------------------

@dataclass
class ChainAnalysis:
    """Complete analysis of a single kill chain."""
    chain: KillChain
    narrative_md: str = ""
    remediation_md: str = ""
    compliance_violations: Dict[str, List[str]] = field(default_factory=dict)
    cwe_ids: List[str] = field(default_factory=list)
    chain_breaking_fix: str = ""
    estimated_business_impact: str = ""
    attack_complexity: str = ""  # LOW, MEDIUM, HIGH


@dataclass
class SynthesisReport:
    """Full synthesis report for all chains in a run."""
    run_id: str = ""
    total_chains: int = 0
    critical_chains: int = 0
    verified_chains: int = 0
    chain_analyses: List[ChainAnalysis] = field(default_factory=list)
    executive_summary_md: str = ""
    top_remediation_priorities: List[str] = field(default_factory=list)
    investigation_tasks: List[Dict[str, Any]] = field(default_factory=list)
    compliance_summary: Dict[str, List[str]] = field(default_factory=dict)


class ChainSynthesizer:
    """
    Analyzes kill chain graphs and produces actionable intelligence.

    Uses LLM for narrative generation and remediation planning.
    Uses deterministic logic for compliance mapping and prioritization.
    """

    def __init__(self, llm_provider=None, graph: KillChainGraph = None):
        self._llm = llm_provider
        self._graph = graph

    async def synthesize_full_report(self, graph: Optional[KillChainGraph] = None) -> SynthesisReport:
        """
        Produce a complete synthesis report from the kill chain graph.

        This is the main entry point — called at run finalization.
        """
        g = graph or self._graph
        if not g:
            return SynthesisReport()

        # Step 1: Discover all chains
        chains = g.discover_chains(min_length=2, max_length=8)

        report = SynthesisReport(
            run_id=g._run_id,
            total_chains=len(chains),
            critical_chains=sum(1 for c in chains if c.chain_severity == "CRITICAL"),
            verified_chains=sum(1 for c in chains if c.status == ChainStatus.VERIFIED),
        )

        # Step 2: Analyze each chain
        for chain in chains[:10]:  # Top 10 chains
            analysis = await self._analyze_chain(g, chain)
            report.chain_analyses.append(analysis)

        # Step 3: Generate investigation tasks for hypothetical chains
        report.investigation_tasks = self._generate_investigation_tasks(g)

        # Step 4: Aggregate compliance violations
        report.compliance_summary = self._aggregate_compliance(report.chain_analyses)

        # Step 5: Determine top remediation priorities
        report.top_remediation_priorities = self._prioritize_remediations(report.chain_analyses)

        # Step 6: Generate executive summary
        report.executive_summary_md = await self._generate_executive_summary(report)

        return report

    async def synthesize_mid_run(self, graph: KillChainGraph) -> Dict[str, Any]:
        """
        Lightweight synthesis during a run — returns investigation directives
        for active agents. Called periodically by the orchestrator.
        """
        # Auto-link based on data flows
        new_edges = graph.auto_link_findings()

        # Discover chains with current data
        chains = graph.discover_chains(min_length=2, max_length=6)

        # Generate hypotheses for agents to investigate
        hypotheses = graph.generate_hypothetical_chains()

        return {
            "new_edges_discovered": new_edges,
            "chains_found": len(chains),
            "critical_chains": sum(1 for c in chains if c.chain_severity == "CRITICAL"),
            "investigation_directives": [
                {
                    "hypothesis_id": h["hypothesis_id"],
                    "action": h["investigation_prompt"],
                    "target": h["target_hint"],
                    "vuln_type": h["predicted_vuln_type"],
                    "priority": h["priority"],
                }
                for h in hypotheses[:10]
            ],
            "chain_context_for_agents": graph.format_chains_for_prompt(max_chars=3000),
            "hypothesis_context_for_agents": graph.format_hypotheses_for_prompt(max_chars=2000),
        }

    # -----------------------------------------------------------------------
    # Per-chain analysis
    # -----------------------------------------------------------------------

    async def _analyze_chain(self, graph: KillChainGraph, chain: KillChain) -> ChainAnalysis:
        """Analyze a single kill chain."""
        analysis = ChainAnalysis(chain=chain)

        # Deterministic: compliance mapping
        analysis.compliance_violations = self._map_chain_compliance(chain, graph)

        # Deterministic: CWE collection
        analysis.cwe_ids = self._collect_cwes(chain, graph)

        # Deterministic: attack complexity
        analysis.attack_complexity = self._assess_complexity(chain, graph)

        # LLM: narrative generation
        if self._llm:
            analysis.narrative_md = await self._generate_narrative(chain, graph)
            analysis.remediation_md = await self._generate_remediation(chain, graph)
            analysis.chain_breaking_fix = self._extract_chain_breaker(analysis.remediation_md)
            analysis.estimated_business_impact = self._estimate_impact(chain, graph)

        # Write narrative back to chain
        chain.narrative_md = analysis.narrative_md
        chain.remediation_md = analysis.remediation_md

        return analysis

    # -----------------------------------------------------------------------
    # LLM-powered generation
    # -----------------------------------------------------------------------

    async def _generate_narrative(self, chain: KillChain, graph: KillChainGraph) -> str:
        """Use LLM to generate attack narrative for a chain."""
        # Build the chain description for the LLM
        steps = []
        for i, node_id in enumerate(chain.node_ids):
            node = graph.get_node(node_id)
            if not node:
                continue
            steps.append(
                f"Step {i + 1}: {node.title}\n"
                f"  Type: {node.vulnerability_type}\n"
                f"  Target: {node.affected_target}\n"
                f"  Evidence: {node.evidence_summary}\n"
                f"  Data obtained: {', '.join(node.data_obtained)}\n"
                f"  Severity: {node.severity}\n"
                f"  MITRE: {node.mitre_tactic}/{node.mitre_technique}"
            )

        # Get edges for data flow context
        edges = []
        for i in range(len(chain.node_ids) - 1):
            for edge in graph.get_edges_from(chain.node_ids[i]):
                if edge.to_node == chain.node_ids[i + 1]:
                    edges.append(
                        f"  {chain.node_ids[i]} → {chain.node_ids[i + 1]}: "
                        f"{edge.relation} (data: {edge.data_flow})"
                    )

        prompt = (
            f"Kill Chain: {chain.title}\n"
            f"Overall Severity: {chain.chain_severity}\n"
            f"Status: {chain.status}\n\n"
            f"Steps:\n" + "\n\n".join(steps) + "\n\n"
            f"Data Flows:\n" + "\n".join(edges) + "\n\n"
            f"Write the attack narrative."
        )

        try:
            response = await self._llm.acomplete(
                system_prompt=CHAIN_NARRATIVE_SYSTEM_PROMPT,
                prompt=prompt,
                temperature=0.2,
                max_tokens=2000,
            )
            return response.strip()
        except Exception as exc:
            logger.warning("ChainSynthesizer: narrative generation failed: %s", exc)
            return self._fallback_narrative(chain, graph)

    async def _generate_remediation(self, chain: KillChain, graph: KillChainGraph) -> str:
        """Use LLM to generate remediation plan for a chain."""
        steps = []
        for node_id in chain.node_ids:
            node = graph.get_node(node_id)
            if not node:
                continue
            cwe = CWE_MAP.get(node.vulnerability_type, "Unknown")
            steps.append(
                f"- {node.title} ({node.vulnerability_type}, {cwe}) on {node.affected_target}"
            )

        prompt = (
            f"Kill Chain: {chain.title}\n"
            f"Severity: {chain.chain_severity}\n"
            f"Steps:\n" + "\n".join(steps) + "\n\n"
            f"Provide remediation strategy. Identify the single chain-breaking fix."
        )

        try:
            response = await self._llm.acomplete(
                system_prompt=CHAIN_REMEDIATION_SYSTEM_PROMPT,
                prompt=prompt,
                temperature=0.1,
                max_tokens=1500,
            )
            return response.strip()
        except Exception as exc:
            logger.warning("ChainSynthesizer: remediation generation failed: %s", exc)
            return ""

    async def _generate_executive_summary(self, report: SynthesisReport) -> str:
        """Generate executive summary for the full report."""
        if not self._llm:
            return self._fallback_executive_summary(report)

        chain_summaries = []
        for analysis in report.chain_analyses[:5]:
            chain_summaries.append(
                f"- **{analysis.chain.title}** [{analysis.chain.chain_severity}]: "
                f"{len(analysis.chain.node_ids)} steps, "
                f"confidence {analysis.chain.total_confidence:.0%}, "
                f"complexity {analysis.attack_complexity}"
            )

        prompt = (
            f"## Security Assessment Summary\n\n"
            f"Total kill chains discovered: {report.total_chains}\n"
            f"Critical chains: {report.critical_chains}\n"
            f"Verified chains: {report.verified_chains}\n\n"
            f"Top chains:\n" + "\n".join(chain_summaries) + "\n\n"
            f"Top remediation priorities:\n"
            + "\n".join(f"- {r}" for r in report.top_remediation_priorities[:5])
            + "\n\nWrite a 3-paragraph executive summary for the CISO."
        )

        try:
            response = await self._llm.acomplete(
                system_prompt="You are a security consultant writing an executive summary. Be concise, factual, and prioritize business impact.",
                prompt=prompt,
                temperature=0.1,
                max_tokens=800,
            )
            return response.strip()
        except Exception:
            return self._fallback_executive_summary(report)

    # -----------------------------------------------------------------------
    # Deterministic analysis
    # -----------------------------------------------------------------------

    def _map_chain_compliance(
        self, chain: KillChain, graph: KillChainGraph,
    ) -> Dict[str, List[str]]:
        """Map a chain to compliance framework violations."""
        violations: Dict[str, List[str]] = {}
        for tactic in chain.mitre_tactics:
            mapping = MITRE_TO_COMPLIANCE.get(tactic, {})
            for framework, requirements in mapping.items():
                violations.setdefault(framework, []).extend(requirements)

        # Deduplicate
        return {k: list(dict.fromkeys(v)) for k, v in violations.items()}

    def _collect_cwes(self, chain: KillChain, graph: KillChainGraph) -> List[str]:
        """Collect all CWE IDs from chain nodes."""
        cwes = []
        for node_id in chain.node_ids:
            node = graph.get_node(node_id)
            if node and node.vulnerability_type in CWE_MAP:
                cwes.append(CWE_MAP[node.vulnerability_type])
        return list(dict.fromkeys(cwes))

    def _assess_complexity(self, chain: KillChain, graph: KillChainGraph) -> str:
        """Assess how complex this chain is to execute."""
        length = len(chain.node_ids)
        if length <= 2:
            return "LOW"
        elif length <= 4:
            return "MEDIUM"
        else:
            return "HIGH"

    def _estimate_impact(self, chain: KillChain, graph: KillChainGraph) -> str:
        """Estimate business impact of the chain."""
        terminal = graph.get_node(chain.terminal_impact)
        if not terminal:
            return "Unknown"

        impact_map = {
            "impact": "Full system compromise — attacker achieves remote code execution or equivalent",
            "data_exfiltration": "Sensitive data breach — attacker can extract confidential information",
            "privilege_escalation": "Administrative access — attacker gains highest privilege level",
            "persistence": "Persistent backdoor — attacker maintains long-term covert access",
            "credential_access": "Credential theft — attacker obtains authentication material",
            "lateral_movement": "Network pivoting — attacker can reach internal systems",
        }
        return impact_map.get(terminal.node_type, "Security control bypass")

    def _extract_chain_breaker(self, remediation_md: str) -> str:
        """Extract the single chain-breaking fix from remediation text."""
        # Look for the chain-breaking section
        lines = remediation_md.split("\n")
        for i, line in enumerate(lines):
            if "chain-breaking" in line.lower() or "break" in line.lower() and "chain" in line.lower():
                # Return the next non-empty line after the header
                for subsequent in lines[i + 1:]:
                    stripped = subsequent.strip().lstrip("- *")
                    if stripped:
                        return stripped
        return ""

    def _generate_investigation_tasks(self, graph: KillChainGraph) -> List[Dict[str, Any]]:
        """Generate investigation tasks from hypothetical chains."""
        hypotheses = graph.generate_hypothetical_chains()
        tasks = []
        for h in hypotheses[:15]:
            tasks.append({
                "task_id": h["hypothesis_id"],
                "type": "chain_verification",
                "source_finding": h["source_finding"],
                "investigate": h["predicted_vuln_type"],
                "action": h["investigation_prompt"],
                "target": h["target_hint"],
                "priority": h["priority"],
                "data_dependency": h["data_available"],
            })
        return tasks

    def _prioritize_remediations(self, analyses: List[ChainAnalysis]) -> List[str]:
        """Determine top remediation priorities across all chains."""
        fixes = []
        for analysis in analyses:
            if analysis.chain_breaking_fix:
                fixes.append({
                    "fix": analysis.chain_breaking_fix,
                    "severity": analysis.chain.chain_severity,
                    "chains_broken": 1,
                    "complexity": analysis.attack_complexity,
                })

        # Count how many chains each fix breaks (by similarity)
        # For now, just sort by severity
        severity_rank = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1}
        fixes.sort(key=lambda f: severity_rank.get(f["severity"], 0), reverse=True)
        return [f["fix"] for f in fixes[:10]]

    def _aggregate_compliance(
        self, analyses: List[ChainAnalysis],
    ) -> Dict[str, List[str]]:
        """Aggregate compliance violations across all chains."""
        combined: Dict[str, List[str]] = {}
        for analysis in analyses:
            for framework, violations in analysis.compliance_violations.items():
                combined.setdefault(framework, []).extend(violations)
        return {k: list(dict.fromkeys(v)) for k, v in combined.items()}

    # -----------------------------------------------------------------------
    # Fallbacks (no LLM available)
    # -----------------------------------------------------------------------

    def _fallback_narrative(self, chain: KillChain, graph: KillChainGraph) -> str:
        """Generate a basic narrative without LLM."""
        lines = [f"# {chain.title}\n"]
        lines.append(f"**Severity**: {chain.chain_severity} | **Status**: {chain.status}\n")

        for i, node_id in enumerate(chain.node_ids):
            node = graph.get_node(node_id)
            if not node:
                continue
            prefix = "Entry Point" if i == 0 else f"Step {i + 1}"
            lines.append(
                f"## {prefix}: {node.title}\n"
                f"- **Target**: {node.affected_target}\n"
                f"- **Type**: {node.vulnerability_type} ({node.severity})\n"
                f"- **Evidence**: {node.evidence_summary}\n"
                f"- **Data Obtained**: {', '.join(node.data_obtained)}\n"
            )

        return "\n".join(lines)

    def _fallback_executive_summary(self, report: SynthesisReport) -> str:
        """Generate basic executive summary without LLM."""
        return (
            f"## Executive Summary\n\n"
            f"Security assessment discovered **{report.total_chains} kill chains**, "
            f"of which **{report.critical_chains}** are rated CRITICAL and "
            f"**{report.verified_chains}** have been fully verified with proof-of-concept.\n\n"
            f"Each kill chain represents a complete compromise path that an attacker "
            f"could follow from initial access to maximum impact. "
            f"Remediation should prioritize chain-breaking fixes that disrupt "
            f"the highest number of chains simultaneously."
        )
