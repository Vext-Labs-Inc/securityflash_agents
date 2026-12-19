"""LLM-powered strategist for autonomous pentesting decisions."""
import json
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from apps.api.models.tool_execution import ToolExecution, ToolExecutionStatus
from apps.agentic_orchestrator.tool_registry import TOOL_CONTRACTS, extract_allowlist, prioritize_targets
from apps.agentic_orchestrator.prompts import (
    STRATEGIST_SYSTEM_PROMPT,
    REASON_NEXT_ACTIONS_TEMPLATE,
)
from apps.unified_agent.specialized_prompts import ROLE_EXPERTISE, AgentRoleType

logger = logging.getLogger(__name__)

_OUTPUT_TRUNCATE_CHARS = 2000
_MAX_EXECUTIONS_IN_PROMPT = 30

_TERMINAL_STATUSES = {
    ToolExecutionStatus.SUCCESS,
    ToolExecutionStatus.ERROR,
    ToolExecutionStatus.TIMEOUT,
    ToolExecutionStatus.BLOCKED,
}

# Signal-to-role mapping: detected signals map to relevant ROLE_EXPERTISE
_SIGNAL_ROLE_MAP: Dict[str, List[AgentRoleType]] = {
    "DATABASE_ERROR": [AgentRoleType.INJECTION],
    "XSS_SIGNAL": [AgentRoleType.XSS_SPECIALIST],
    "AUTH_SURFACE": [AgentRoleType.AUTH_LOGIN, AgentRoleType.AUTH_SESSION],
    "INJECTABLE_PARAM": [AgentRoleType.API_FUZZER, AgentRoleType.INPUT_VALIDATOR],
    "TECH_FINGERPRINT": [AgentRoleType.INFRASTRUCTURE],
    "INFO_LEAK": [AgentRoleType.RECON],
    "SENSITIVE_FILE": [AgentRoleType.RECON],
    "CVE_MATCH": [AgentRoleType.INFRASTRUCTURE, AgentRoleType.INJECTION],
    "TECH_VERSION_DETECTED": [AgentRoleType.INFRASTRUCTURE, AgentRoleType.RECON],
    "EXPLOIT_AVAILABLE": [AgentRoleType.INJECTION, AgentRoleType.XSS_SPECIALIST],
}

# Phase progression for deterministic fallback
_RECON_TOOLS = {"amass", "httpx", "masscan"}
_ENUM_TOOLS = {"gospider", "hakrawler", "gau", "waybackurls"}
_DISCOVERY_TOOLS = {"paramspider", "arjun"}
_SCANNING_TOOLS = {"nuclei", "nikto", "sqlmap", "testssl", "sslyze", "wpscan"}


@dataclass
class StrategistResult:
    actions: List[Dict[str, Any]]
    reasoning: str
    should_stop: bool
    phase: str
    system_prompt: str = ""
    user_prompt: str = ""


class AgenticStrategist:
    """Calls LLM to decide next pentesting actions based on completed tool outputs."""

    def __init__(self, llm) -> None:
        self.llm = llm

    def reason_next_actions(
        self,
        objective: str,
        scope: Dict[str, Any],
        completed_executions: List[ToolExecution],
        reasoning_round: int = 1,
        max_rounds: int = 10,
        max_actions: int = 10,
        browser_findings: Optional[List[Dict[str, Any]]] = None,
        validated_findings: Optional[List[Dict[str, Any]]] = None,
        past_findings: Optional[List[Dict[str, Any]]] = None,
    ) -> StrategistResult:
        """Analyze completed outputs and return next actions."""
        try:
            return self._reason_with_llm(
                objective, scope, completed_executions,
                reasoning_round, max_rounds, max_actions,
                browser_findings=browser_findings,
                validated_findings=validated_findings,
                past_findings=past_findings,
            )
        except Exception as exc:
            logger.warning("LLM reasoning failed, using fallback: %s", exc)
            return self._fallback_next_actions(scope, completed_executions)

    def _reason_with_llm(
        self,
        objective: str,
        scope: Dict[str, Any],
        completed_executions: List[ToolExecution],
        reasoning_round: int,
        max_rounds: int,
        max_actions: int,
        browser_findings: Optional[List[Dict[str, Any]]] = None,
        validated_findings: Optional[List[Dict[str, Any]]] = None,
        past_findings: Optional[List[Dict[str, Any]]] = None,
    ) -> StrategistResult:
        targets = extract_allowlist(scope)
        # Prioritize targets: main site first, infrastructure last
        targets = prioritize_targets(targets)
        scope_str = ", ".join(targets) if targets else "none"
        logger.info("Scope targets for LLM prompt: %s (raw scope keys: %s)", scope_str, list(scope.keys()) if isinstance(scope, dict) else type(scope))

        # Build tool results summary
        tool_results = self._format_tool_results(completed_executions)
        succeeded = sum(1 for e in completed_executions if e.status == ToolExecutionStatus.SUCCESS)
        failed = len(completed_executions) - succeeded

        # Load learning context from past runs
        learning_context = ""
        try:
            from eval.outcome_logger import load_recent_outcomes, build_learning_context
            outcomes = load_recent_outcomes(limit=30)
            if outcomes:
                learning_context = build_learning_context(outcomes)
        except Exception:
            pass  # No outcomes yet — that's fine

        # Format browser findings if present
        browser_findings_str = ""
        if browser_findings:
            bf_lines = []
            for finding in browser_findings[:20]:  # Cap at 20
                f_type = finding.get("type", "unknown")
                f_desc = finding.get("description", "")
                f_content = str(finding.get("content", ""))[:300]
                bf_lines.append(f"- [{f_type}] {f_desc}: {f_content}")
            browser_findings_str = "\n".join(bf_lines)

        # Format validated findings feedback
        validated_findings_str = ""
        if validated_findings:
            vf_lines = []
            for finding in validated_findings[:30]:  # Cap at 30
                status = finding.get("validation_status", "PENDING")
                title = finding.get("title", "Unknown")
                vuln_type = finding.get("vulnerability_type", "")
                target = finding.get("affected_target", "")
                confidence = finding.get("confidence", 0)
                vf_lines.append(f"- [{status}] {title} ({vuln_type}) @ {target} (confidence: {confidence:.0%})")
            validated_findings_str = "\n".join(vf_lines)

        # Format cross-run learning from past findings (VALIDATED + FALSE_POSITIVE from previous runs)
        past_findings_str = ""
        if past_findings:
            validated_past = [f for f in past_findings if f.get("validation_status") == "VALIDATED"]
            fp_past = [f for f in past_findings if f.get("validation_status") == "FALSE_POSITIVE"]

            pf_lines = []
            if validated_past:
                pf_lines.append("### Previously VALIDATED Vulnerabilities (regression test these!):")
                for f in validated_past[:30]:
                    title = f.get("title", "Unknown")
                    sev = f.get("severity", "?")
                    target = f.get("affected_target", "?")
                    ftype = f.get("finding_type", "")
                    pf_lines.append(f"- [{sev}] {title} ({ftype}) @ {target} — RE-TEST to check if still exploitable")

            if fp_past:
                pf_lines.append("\n### Previous FALSE POSITIVES (avoid repeating these patterns):")
                for f in fp_past[:30]:
                    title = f.get("title", "Unknown")
                    target = f.get("affected_target", "?")
                    notes = f.get("validator_notes", "")
                    ftype = f.get("finding_type", "")
                    reason = f" — Reason: {notes}" if notes else ""
                    pf_lines.append(f"- [FP] {title} ({ftype}) @ {target}{reason}")
                pf_lines.append("\nDo NOT repeat the same false positive patterns. Try DIFFERENT attack vectors on these targets.")

            past_findings_str = "\n".join(pf_lines)

        # Build technique reference from detected signals in tool output
        technique_ref = self._build_technique_reference(completed_executions)

        user_prompt = REASON_NEXT_ACTIONS_TEMPLATE.format(
            objective=objective,
            scope_targets=scope_str,
            round=reasoning_round,
            max_rounds=max_rounds,
            completed_count=succeeded,
            failed_count=failed,
            tool_results=tool_results,
            max_actions=max_actions,
            browser_findings=browser_findings_str or "No browser findings yet.",
            validated_findings=validated_findings_str or "No validated findings yet. Keep hunting!",
            learning_context=learning_context or "No past run data available yet.",
            past_findings_context=past_findings_str or "No findings from previous runs. This is a fresh assessment.",
            technique_reference=technique_ref,
        )

        response_schema = {
            "type": "object",
            "required": ["phase", "reasoning", "should_stop", "actions"],
            "properties": {
                "phase": {"type": "string"},
                "reasoning": {"type": "string"},
                "should_stop": {"type": "boolean"},
                "actions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["tool", "input", "description"],
                        "properties": {
                            "tool": {"type": "string"},
                            "input": {"type": "object"},
                            "description": {"type": "string"},
                        },
                    },
                },
            },
        }

        # Use sync version for non-async context (BedrockProvider has chat_json_sync)
        chat_method = getattr(self.llm, 'chat_json_sync', None) or self.llm.chat_json
        parsed = chat_method(
            system_prompt=STRATEGIST_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
            json_schema=response_schema,
            temperature=0.3,
        )

        # Filter out unknown tools
        valid_actions = []
        for action in parsed.get("actions", []):
            tool_name = action.get("tool")
            if tool_name not in TOOL_CONTRACTS:
                logger.warning("LLM suggested unknown tool %s, skipping", tool_name)
                continue
            action["id"] = str(uuid.uuid4())
            valid_actions.append(action)

        return StrategistResult(
            actions=valid_actions[:max_actions],
            reasoning=parsed.get("reasoning", ""),
            should_stop=parsed.get("should_stop", False),
            phase=parsed.get("phase", "unknown"),
            system_prompt=STRATEGIST_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )

    def _format_tool_results(self, executions: List[ToolExecution]) -> str:
        """Format completed tool executions for the LLM prompt."""
        if not executions:
            return "No tools have completed yet."

        # Take most recent executions to fit token budget
        recent = executions[-_MAX_EXECUTIONS_IN_PROMPT:]
        lines = []
        for ex in recent:
            status = ex.status.value if hasattr(ex.status, "value") else str(ex.status)
            output_str = ""
            if ex.output:
                raw = json.dumps(ex.output) if isinstance(ex.output, dict) else str(ex.output)
                if len(raw) > _OUTPUT_TRUNCATE_CHARS:
                    raw = raw[:_OUTPUT_TRUNCATE_CHARS] + "...(truncated)"
                output_str = raw
            elif ex.error_detail:
                output_str = f"ERROR: {ex.error_detail}"
            else:
                output_str = "(no output)"

            target = ""
            if ex.input and isinstance(ex.input, dict):
                target = ex.input.get("target", "")

            # Auto-detect signals in tool output for strategist attention
            signals = self._detect_signals(output_str)
            signal_tag = f" [SIGNALS: {', '.join(signals)}]" if signals else ""

            lines.append(f"### {ex.tool_name} → {status} (target: {target}){signal_tag}\n{output_str}\n")

        return "\n".join(lines)

    def _build_technique_reference(
        self, completed_executions: List[ToolExecution]
    ) -> str:
        """Build condensed technique reference from detected signals in tool output.

        Maps signals to relevant ROLE_EXPERTISE entries so the strategist
        has deep attack knowledge for the specific vulnerabilities detected.
        """
        # Collect all signals from completed tool outputs
        all_signals: Set[str] = set()
        for ex in completed_executions[-_MAX_EXECUTIONS_IN_PROMPT:]:
            if ex.output:
                raw = json.dumps(ex.output) if isinstance(ex.output, dict) else str(ex.output)
                signals = self._detect_signals(raw)
                all_signals.update(signals)

        if not all_signals:
            return ""

        # Map signals to relevant roles (deduplicated)
        relevant_roles: Set[AgentRoleType] = set()
        for signal in all_signals:
            roles = _SIGNAL_ROLE_MAP.get(signal, [])
            relevant_roles.update(roles)

        if not relevant_roles:
            return ""

        # Build condensed technique reference (truncate each role to ~500 chars)
        sections = []
        for role in relevant_roles:
            expertise = ROLE_EXPERTISE.get(role, "")
            if expertise:
                # Take first ~500 chars (usually the most actionable techniques)
                truncated = expertise.strip()[:500]
                if len(expertise.strip()) > 500:
                    truncated += "\n...(more techniques available)"
                sections.append(truncated)

        if not sections:
            return ""

        header = f"## Relevant Attack Techniques (based on signals: {', '.join(sorted(all_signals))})\n\n"
        return header + "\n\n".join(sections)

    @staticmethod
    def _detect_signals(output: str) -> List[str]:
        """Detect actionable security signals in tool output."""
        signals = []
        lower = output.lower()
        if any(s in lower for s in ['mysql', 'sqlstate', 'syntax error', 'ora-', 'pg_query', 'pdo', 'jdbc']):
            signals.append("DATABASE_ERROR")
        if any(s in lower for s in ['<script', 'reflected', 'xss', 'alert(', 'onerror=']):
            signals.append("XSS_SIGNAL")
        if any(s in lower for s in ['x-powered-by', 'server:', 'wp-content', 'wp-admin']):
            signals.append("TECH_FINGERPRINT")
        if any(s in lower for s in ['?id=', '?user=', '?file=', '?page=', '?url=', '?redirect=']):
            signals.append("INJECTABLE_PARAM")
        if any(s in lower for s in ['login', 'signin', 'auth', '/admin', 'dashboard', 'panel']):
            signals.append("AUTH_SURFACE")
        if any(s in lower for s in ['stack trace', 'traceback', 'debug', 'exception', 'error:']):
            signals.append("INFO_LEAK")
        if any(s in lower for s in ['.git/', '.env', 'backup', '.bak', '.old', 'config.']):
            signals.append("SENSITIVE_FILE")
        return signals

    def _extract_discovered_urls(self, completed_executions: List[ToolExecution]) -> Set[str]:
        """Extract newly discovered URLs/endpoints from tool outputs for iterative scanning."""
        discovered = set()
        for ex in completed_executions:
            if ex.status != ToolExecutionStatus.SUCCESS or not ex.output:
                continue
            output = ex.output
            if not isinstance(output, dict):
                continue
            stdout = output.get("stdout", "")

            # Extract from structured outputs if present
            for key in ("urls", "endpoints"):
                for url in output.get(key, []) or []:
                    if isinstance(url, str) and url.startswith("http"):
                        discovered.add(url)

            # Parse stdout for URL-like lines
            if isinstance(stdout, str):
                for line in stdout.split("\n"):
                    line = line.strip()
                    if line.startswith("http"):
                        discovered.add(line)

        return discovered

    def _get_scanned_targets(self, completed_executions: List[ToolExecution]) -> Set[str]:
        """Get targets that have already been scanned by vuln tools."""
        scanned = set()
        for ex in completed_executions:
            if ex.tool_name in _SCANNING_TOOLS and ex.input:
                target = ex.input.get("target", "")
                if target:
                    scanned.add(target)
        return scanned

    def _fallback_next_actions(
        self,
        scope: Dict[str, Any],
        completed_executions: List[ToolExecution],
    ) -> StrategistResult:
        """Deterministic fallback when LLM is unavailable - continuous hunting mode."""
        targets = extract_allowlist(scope)
        completed_tools: Set[str] = set()
        completed_by_target: Dict[str, Set[str]] = {}

        for ex in completed_executions:
            if ex.status == ToolExecutionStatus.SUCCESS:
                completed_tools.add(ex.tool_name)
                # Track per-target completion
                if ex.input and isinstance(ex.input, dict):
                    target = ex.input.get("target", "")
                    if target:
                        if target not in completed_by_target:
                            completed_by_target[target] = set()
                        completed_by_target[target].add(ex.tool_name)

        actions: List[Dict[str, Any]] = []

        # Determine which phase to advance to
        has_recon = bool(completed_tools & _RECON_TOOLS)
        has_enum = bool(completed_tools & _ENUM_TOOLS)
        has_discovery = bool(completed_tools & _DISCOVERY_TOOLS)
        has_scanning = bool(completed_tools & _SCANNING_TOOLS)

        # CONTINUOUS HUNTING MODE: After initial scan, iterate with discovered data
        if has_scanning:
            # Extract newly discovered URLs from tool outputs
            discovered_urls = self._extract_discovered_urls(completed_executions)
            already_scanned = self._get_scanned_targets(completed_executions)

            # Find URLs we haven't scanned yet
            new_targets = discovered_urls - already_scanned

            # Filter to in-scope targets only
            scope_domains = set()
            for t in targets:
                domain = t.replace("https://", "").replace("http://", "").split("/")[0]
                scope_domains.add(domain)

            in_scope_new = []
            for url in new_targets:
                url_domain = url.replace("https://", "").replace("http://", "").split("/")[0]
                if any(url_domain.endswith(sd) or sd.endswith(url_domain) for sd in scope_domains):
                    in_scope_new.append(url)

            if in_scope_new:
                # Create scanning actions for newly discovered URLs
                phase = "iterative_scanning"
                scan_tools = ["nuclei"]
                for url in in_scope_new[:15]:  # Cap at 15 new targets per iteration
                    for tool_name in scan_tools:
                        # Skip if already done for this target
                        if url in completed_by_target and tool_name in completed_by_target[url]:
                            continue
                        contract = TOOL_CONTRACTS.get(tool_name)
                        if not contract:
                            continue
                        actions.append({
                            "id": str(uuid.uuid4()),
                            "tool": tool_name,
                            "input": {"target": url},
                            "description": f"Iterative scan of discovered endpoint: {url[:50]}",
                        })

                if actions:
                    logger.info(f"Continuous hunting: found {len(in_scope_new)} new targets to scan")
                    return StrategistResult(
                        actions=actions[:20],
                        reasoning=f"Continuous hunting mode: scanning {len(in_scope_new)} newly discovered endpoints.",
                        should_stop=False,
                        phase=phase,
                    )

            # No new targets - truly complete
            return StrategistResult(
                actions=[],
                reasoning="Continuous hunting exhausted: all discovered endpoints scanned, no new targets found.",
                should_stop=True,
                phase="complete",
            )

        # Initial phases
        if has_recon and not has_enum:
            phase = "enumeration"
            tool_set = ["gospider", "hakrawler", "gau", "waybackurls"]
        elif has_enum and not has_discovery:
            phase = "discovery"
            tool_set = ["paramspider", "arjun"]
        elif has_discovery and not has_scanning:
            phase = "scanning"
            tool_set = ["nuclei", "nikto", "sslyze"]
        else:
            # Start with recon if nothing done
            phase = "reconnaissance"
            tool_set = ["amass", "httpx", "masscan"]

        for target in targets:
            url = target if target.startswith("http") else f"https://{target}"
            for tool_name in tool_set:
                # Check per-target completion
                target_done = completed_by_target.get(url, set()) | completed_by_target.get(target, set())
                if tool_name in target_done:
                    continue
                contract = TOOL_CONTRACTS.get(tool_name)
                if not contract:
                    continue
                url_tools = {
                    "httpx", "gospider", "hakrawler", "gau", "waybackurls",
                    "paramspider", "arjun", "nuclei", "nikto", "sqlmap",
                    "testssl", "sslyze", "wpscan",
                }
                inp = {"target": url if tool_name in url_tools else target}
                actions.append({
                    "id": str(uuid.uuid4()),
                    "tool": tool_name,
                    "input": inp,
                    "description": f"Fallback: {contract.description}",
                })

        return StrategistResult(
            actions=actions[:10],
            reasoning=f"Fallback mode: advancing to {phase} phase.",
            should_stop=False,
            phase=phase,
        )
