"""
Graph-based execution planner for agentic orchestrator.

Generates ExecutionGraphs from templates or LLM output, and handles
mid-run replanning based on runtime signals (WAF detection, failures,
coverage gaps).
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from apps.agentic_orchestrator.execution_graph import (
    ExecutionGraph,
    GraphNode,
    NodeStatus,
    parallel,
    sequence,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Valid command IDs — must stay in sync with PHASE_TASK_MAP / tool registry
# ---------------------------------------------------------------------------
VALID_COMMAND_IDS: Set[str] = {
    # DNS / Recon
    "dns.subdomain_enum",
    "dns.resolve",
    "secret.trufflehog",
    # Web crawling
    "web.crawl",
    "network.port_scan",
    "network.fast_scan",
    "web.js_endpoints",
    "secret.js_secrets",
    # Enumeration
    "web.directory_brute",
    "web.param_discovery",
    "api.endpoint_probe",
    "api.route_brute",
    # Browser
    "browser.auth_test",
    # Scanning / DAST
    "web.dast_scan",
    "ssl.analyze",
    "ssl.test",
    "vuln.xss",
    "vuln.crlf",
    "vuln.sqli",
    "vuln.cmdi",
    "sast.semgrep",
    "supply_chain.trivy",
    # Operator chains
    "RECON_CHAIN",
    "ENUM_CHAIN",
    "SCAN_CHAIN",
}

REPLAN_TRIGGERS = {"waf_detected", "high_failure_rate", "coverage_gap"}

SYSTEM_PROMPT = (
    "You are a penetration testing planner. Given the current attack surface, "
    "coverage gaps, and WAF information, produce an execution plan as a JSON "
    "array of nodes.\n\n"
    "Each node is an object with these fields:\n"
    '  - "id": unique string identifier (e.g. "n1", "n2")\n'
    '  - "command_id": one of the valid command IDs provided\n'
    '  - "task_type": one of RECON, ENUM, SCAN, BROWSER, OPERATOR_CHAIN\n'
    '  - "dependencies": array of node ids that must complete first (may be empty)\n'
    '  - "domain": target domain string\n'
    '  - "input_params": object with command-specific parameters\n\n'
    "Output ONLY the JSON array, no commentary."
)


class GraphPlanner:
    """Generates and mutates ExecutionGraphs for a pentest run."""

    def __init__(self, llm_caller: Optional[Callable] = None) -> None:
        """
        Args:
            llm_caller: Optional async callable(system_prompt, user_prompt) -> str.
                        If None, only template-based planning is available.
        """
        self._llm = llm_caller
        self._enabled = os.getenv(
            "VEXT_EXECUTION_GRAPH_ENABLED", "false"
        ).lower() in ("true", "1", "yes")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def plan_from_template(
        self,
        domains: List[str],
        profile: str = "default",
    ) -> ExecutionGraph:
        """Build an ExecutionGraph from a predefined template.

        Args:
            domains: Target domains.
            profile: Template profile name.  Currently only ``"default"``
                     is implemented.

        Returns:
            A ready-to-execute :class:`ExecutionGraph`.
        """
        if not self._enabled:
            logger.info("Execution graph disabled; returning minimal template")

        logger.info(
            "Planning from template profile=%s domains=%s", profile, domains
        )

        if profile == "default":
            return ExecutionGraph.template_recon_enum_scan(domains)

        # Future profiles: stealth, fast, thorough
        logger.warning(
            "Unknown profile '%s', falling back to default", profile
        )
        return ExecutionGraph.template_recon_enum_scan(domains)

    async def plan_with_llm(
        self,
        slate: Dict[str, Any],
        coverage_gaps: List[str],
        waf_info: Dict[str, Any],
        domains: List[str],
    ) -> ExecutionGraph:
        """Use the LLM to produce a context-aware execution graph.

        Falls back to :meth:`plan_from_template` on any failure.
        """
        if not self._enabled:
            logger.info("Graph planning disabled, using template fallback")
            return self.plan_from_template(domains)

        if self._llm is None:
            logger.warning("No LLM caller configured, using template fallback")
            return self.plan_from_template(domains)

        try:
            system_prompt, user_prompt = self._build_planning_prompt(
                slate, coverage_gaps, waf_info, domains
            )
            logger.info("Requesting LLM-based execution plan")
            llm_output = await self._llm(system_prompt, user_prompt)

            graph = self._parse_llm_graph(llm_output, domains)
            if graph is None:
                logger.warning("Failed to parse LLM graph output, using template")
                return self.plan_from_template(domains)

            if not self._validate_graph(graph):
                logger.warning("LLM graph failed validation, using template")
                return self.plan_from_template(domains)

            logger.info(
                "LLM-planned graph: %d nodes", len(graph.nodes)
            )
            return graph

        except Exception:
            logger.exception("LLM planning failed, falling back to template")
            return self.plan_from_template(domains)

    async def replan(
        self,
        graph: ExecutionGraph,
        trigger: str,
        slate: Dict[str, Any],
    ) -> ExecutionGraph:
        """Mutate or replace the graph in response to a runtime signal.

        Args:
            graph: The current execution graph.
            trigger: One of ``"waf_detected"``, ``"high_failure_rate"``,
                     ``"coverage_gap"``.
            slate: Current attack-surface slate from the orchestrator.

        Returns:
            Modified (or new) ExecutionGraph.
        """
        if trigger not in REPLAN_TRIGGERS:
            logger.warning("Unknown replan trigger: %s", trigger)
            return graph

        logger.info("Replanning graph — trigger=%s", trigger)

        # If LLM is available, attempt intelligent replanning
        if self._llm is not None and self._enabled:
            try:
                return await self._replan_with_llm(graph, trigger, slate)
            except Exception:
                logger.exception(
                    "LLM replanning failed, applying heuristic rules"
                )

        # Heuristic replanning (no LLM required)
        return self._replan_heuristic(graph, trigger, slate)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_graph(self, graph: ExecutionGraph) -> bool:
        """Validate that an LLM-generated graph is safe to execute."""
        node_ids = {n.id for n in graph.nodes}

        for node in graph.nodes:
            if node.command_id not in VALID_COMMAND_IDS:
                logger.error(
                    "Invalid command_id '%s' in node '%s'",
                    node.command_id,
                    node.id,
                )
                return False

            for dep in node.dependencies:
                if dep not in node_ids:
                    logger.error(
                        "Node '%s' depends on unknown node '%s'",
                        node.id,
                        dep,
                    )
                    return False

        # DAG validation is handled by ExecutionGraph internally, but
        # call it explicitly for safety.
        try:
            graph._validate_dag()
        except Exception as exc:
            logger.error("Graph DAG validation failed: %s", exc)
            return False

        return True

    # ------------------------------------------------------------------
    # Prompt building
    # ------------------------------------------------------------------

    def _build_planning_prompt(
        self,
        slate: Dict[str, Any],
        coverage_gaps: List[str],
        waf_info: Dict[str, Any],
        domains: List[str],
    ) -> Tuple[str, str]:
        """Construct (system_prompt, user_prompt) for the LLM planner."""
        user_data = {
            "domains": domains,
            "attack_slate": slate,
            "coverage_gaps": coverage_gaps,
            "waf_info": waf_info,
            "valid_command_ids": sorted(VALID_COMMAND_IDS),
            "available_chains": ["RECON_CHAIN", "ENUM_CHAIN", "SCAN_CHAIN"],
            "constraints": [
                "DNS/recon nodes must complete before enumeration nodes.",
                "Enumeration nodes must complete before scan nodes.",
                "WAF-protected targets should use stealth tools first.",
                "Limit parallel scan nodes to 5 per domain.",
            ],
        }

        user_prompt = json.dumps(user_data, indent=2, default=str)
        return SYSTEM_PROMPT, user_prompt

    # ------------------------------------------------------------------
    # LLM output parsing
    # ------------------------------------------------------------------

    def _parse_llm_graph(
        self,
        llm_output: str,
        domains: List[str],
    ) -> Optional[ExecutionGraph]:
        """Parse the LLM's JSON output into an ExecutionGraph."""
        try:
            # Strip markdown code fences if present
            cleaned = llm_output.strip()
            match = re.search(
                r"```(?:json)?\s*\n?(.*?)```", cleaned, re.DOTALL
            )
            if match:
                cleaned = match.group(1).strip()

            node_dicts = json.loads(cleaned)
            if not isinstance(node_dicts, list):
                logger.error("LLM output is not a JSON array")
                return None

            nodes: List[GraphNode] = []
            for nd in node_dicts:
                node = GraphNode(
                    id=str(nd["id"]),
                    command_id=str(nd["command_id"]),
                    task_type=str(nd.get("task_type", "SCAN")),
                    dependencies=[str(d) for d in nd.get("dependencies", [])],
                    domain=str(nd.get("domain", domains[0] if domains else "")),
                    input_params=nd.get("input_params", {}),
                    status=NodeStatus.PENDING,
                )
                nodes.append(node)

            if not nodes:
                logger.error("LLM produced empty node list")
                return None

            graph = ExecutionGraph(nodes=nodes)
            logger.info("Parsed %d nodes from LLM output", len(nodes))
            return graph

        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            logger.error("Failed to parse LLM graph output: %s", exc)
            return None

    # ------------------------------------------------------------------
    # Heuristic replanning (no LLM)
    # ------------------------------------------------------------------

    def _replan_heuristic(
        self,
        graph: ExecutionGraph,
        trigger: str,
        slate: Dict[str, Any],
    ) -> ExecutionGraph:
        """Apply deterministic heuristic rules for replanning."""
        if trigger == "waf_detected":
            return self._replan_waf(graph)
        elif trigger == "high_failure_rate":
            return self._replan_failures(graph)
        elif trigger == "coverage_gap":
            return self._replan_coverage(graph, slate)
        return graph

    def _replan_waf(self, graph: ExecutionGraph) -> ExecutionGraph:
        """Insert WAF-bypass nodes before all pending SCAN nodes."""
        new_nodes: List[GraphNode] = []
        bypass_counter = 0

        for node in graph.nodes:
            if (
                node.status == NodeStatus.PENDING
                and node.task_type == "SCAN"
            ):
                bypass_id = f"waf_bypass_{bypass_counter}"
                bypass_counter += 1

                bypass_node = GraphNode(
                    id=bypass_id,
                    command_id="web.dast_scan",
                    task_type="SCAN",
                    dependencies=list(node.dependencies),
                    domain=node.domain,
                    input_params={
                        **node.input_params,
                        "waf_bypass": True,
                        "rate_limit": 2,
                    },
                    status=NodeStatus.PENDING,
                )
                new_nodes.append(bypass_node)

                # Make the original node depend on the bypass probe
                node.dependencies = [bypass_id]

        if new_nodes:
            graph.nodes.extend(new_nodes)
            logger.info("Inserted %d WAF bypass nodes", len(new_nodes))

        return graph

    def _replan_failures(self, graph: ExecutionGraph) -> ExecutionGraph:
        """Skip failed subtrees and mark downstream nodes as skipped."""
        failed_ids = {
            n.id for n in graph.nodes if n.status == NodeStatus.FAILED
        }
        if not failed_ids:
            return graph

        # Propagate: any node depending on a failed node is also skipped
        changed = True
        skipped_ids = set(failed_ids)
        while changed:
            changed = False
            for node in graph.nodes:
                if node.id in skipped_ids:
                    continue
                if node.status == NodeStatus.PENDING and any(
                    d in skipped_ids for d in node.dependencies
                ):
                    node.status = NodeStatus.SKIPPED
                    skipped_ids.add(node.id)
                    changed = True

        logger.info(
            "Skipped %d nodes downstream of %d failures",
            len(skipped_ids) - len(failed_ids),
            len(failed_ids),
        )
        return graph

    def _replan_coverage(
        self,
        graph: ExecutionGraph,
        slate: Dict[str, Any],
    ) -> ExecutionGraph:
        """Add scan nodes for uncovered endpoints from the slate."""
        existing_domains = {n.domain for n in graph.nodes}
        endpoints = slate.get("endpoints", [])
        added = 0

        for ep in endpoints:
            domain = ep.get("domain", "")
            if domain and domain not in existing_domains:
                node = GraphNode(
                    id=f"coverage_{added}",
                    command_id="web.dast_scan",
                    task_type="SCAN",
                    dependencies=[],
                    domain=domain,
                    input_params={"base_url": ep.get("url", "")},
                    status=NodeStatus.PENDING,
                )
                graph.nodes.append(node)
                existing_domains.add(domain)
                added += 1

        if added:
            logger.info("Added %d coverage scan nodes", added)

        return graph

    # ------------------------------------------------------------------
    # LLM-based replanning
    # ------------------------------------------------------------------

    async def _replan_with_llm(
        self,
        graph: ExecutionGraph,
        trigger: str,
        slate: Dict[str, Any],
    ) -> ExecutionGraph:
        """Use the LLM for intelligent replanning."""
        current_state = {
            "trigger": trigger,
            "total_nodes": len(graph.nodes),
            "pending": sum(
                1 for n in graph.nodes if n.status == NodeStatus.PENDING
            ),
            "completed": sum(
                1 for n in graph.nodes if n.status == NodeStatus.COMPLETED
            ),
            "failed": sum(
                1 for n in graph.nodes if n.status == NodeStatus.FAILED
            ),
            "slate_summary": {
                "endpoint_count": len(slate.get("endpoints", [])),
                "tech_stack": slate.get("tech_stack", []),
            },
        }

        system_prompt = (
            "You are a penetration testing replanner. The current execution "
            "graph has encountered an issue. Produce a revised JSON array of "
            "NEW nodes to add (same schema as planning). Only output new nodes "
            "to add, not the entire graph. Output ONLY JSON."
        )
        user_prompt = json.dumps(current_state, indent=2, default=str)

        llm_output = await self._llm(system_prompt, user_prompt)

        domains = list({n.domain for n in graph.nodes})
        new_graph = self._parse_llm_graph(llm_output, domains)

        if new_graph is None:
            logger.warning("LLM replan parse failed, using heuristic")
            return self._replan_heuristic(graph, trigger, slate)

        # Merge new nodes into existing graph
        existing_ids = {n.id for n in graph.nodes}
        for node in new_graph.nodes:
            if node.id in existing_ids:
                node.id = f"replan_{node.id}"
            graph.nodes.append(node)

        logger.info(
            "LLM replan added %d nodes (trigger=%s)",
            len(new_graph.nodes),
            trigger,
        )
        return graph
