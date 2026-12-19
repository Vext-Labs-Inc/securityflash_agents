"""
Recon Planner Agent

Goals:
- Map attack surface safely
- Collect endpoint inventory
- Generate DRAFT findings (INFO/LOW) from evidence
- Generate Validation Packs for risky items (manual-only)

Only proposes Tier A safe tools:
- httpx, amass, gospider, hakrawler, gau, waybackurls, paramspider, arjun, masscan, sslyze, testssl
"""
import logging
from typing import List, Dict, Any, Optional
from apps.agents.llm.base import LLMProvider
from apps.agents.clients.control_plane_client import ControlPlaneClient

logger = logging.getLogger(__name__)

# Tier A safe tools (auto-executable)
TIER_A_TOOLS = {
    "httpx": {
        "description": "HTTP probe tool for discovering endpoints",
        "safe_flags": ["url", "timeout"]
    },
    "amass": {
        "description": "Subdomain discovery tool",
        "safe_flags": ["domain"]
    },
    "gospider": {
        "description": "Web crawler for endpoint discovery",
        "safe_flags": ["target", "depth"]
    },
    "hakrawler": {
        "description": "Endpoint discovery crawler",
        "safe_flags": ["target", "depth"]
    },
    "gau": {
        "description": "Archive URL collection",
        "safe_flags": ["target"]
    },
    "waybackurls": {
        "description": "Wayback URL collection",
        "safe_flags": ["target"]
    },
    "paramspider": {
        "description": "Parameter discovery for URLs",
        "safe_flags": ["target"]
    },
    "arjun": {
        "description": "Parameter discovery for endpoints",
        "safe_flags": ["target", "method"]
    },
    "masscan": {
        "description": "Fast port scanning (safe rate limits)",
        "safe_flags": ["target", "ports", "rate"]
    },
    "sslyze": {
        "description": "TLS configuration analysis",
        "safe_flags": ["target"]
    },
    "testssl": {
        "description": "TLS scan using testssl.sh",
        "safe_flags": ["target"]
    }
}


class ReconPlannerAgent:
    """Reconnaissance planning agent using LLM."""
    
    def __init__(
        self,
        llm_provider: LLMProvider,
        control_plane: ControlPlaneClient
    ):
        """
        Initialize Recon Planner Agent.
        
        Args:
            llm_provider: LLM provider for reasoning
            control_plane: Control plane client
        """
        self.llm = llm_provider
        self.control_plane = control_plane
    
    def plan_next_actions(
        self,
        run_context: Dict[str, Any],
        max_proposals: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Plan next actions for a run.
        
        Args:
            run_context: Run context from Control Plane
            max_proposals: Maximum number of proposals to generate
        
        Returns:
            List of ActionSpec proposals (conforming to ActionSpecCreate schema)
        """
        run = run_context["run"]
        scope = run_context.get("scope")
        executions = run_context.get("executions", [])
        findings = run_context.get("findings", [])
        evidence = run_context.get("evidence", [])
        
        # Build context for LLM
        context_summary = self._build_context_summary(
            run, scope, executions, findings, evidence
        )
        
        # Generate proposals using LLM
        system_prompt = self._get_system_prompt()
        messages = [
            {
                "role": "user",
                "content": f"""Current run context:
{context_summary}

Propose the next {max_proposals} reconnaissance actions. Focus on:
1. Discovering new endpoints/subdomains
2. Mapping attack surface
3. Collecting evidence for findings

Only use Tier A safe tools: {', '.join(TIER_A_TOOLS.keys())}
Each action must be safe and non-destructive."""
            }
        ]
        
        json_schema = {
            "type": "object",
            "properties": {
                "proposals": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "tool_name": {"type": "string"},
                            "target": {"type": "string"},
                            "args": {
                                "type": "object",
                                "additionalProperties": True
                            },
                            "justification": {"type": "string"},
                            "risk_tier": {"type": "string", "enum": ["A"]},
                            "expected_artifacts": {"type": "array", "items": {"type": "string"}},
                            "correlation_id": {"type": "string"}
                        },
                        "required": ["tool_name", "target", "args", "justification", "risk_tier"]
                    }
                }
            },
            "required": ["proposals"]
        }
        
        try:
            logger.info(f"Requesting {max_proposals} proposals from LLM...")
            response = self.llm.chat_json(
                system_prompt=system_prompt,
                messages=messages,
                json_schema=json_schema,
                temperature=0.3
            )
            
            logger.info(f"LLM response received: {list(response.keys())}")
            proposals = response.get("proposals", [])
            logger.info(f"Extracted {len(proposals)} proposal(s) from response")
            
            # Validate and format proposals
            formatted_proposals = []
            for proposal in proposals[:max_proposals]:
                # Validate tool is in Tier A
                tool_name = proposal.get("tool_name")
                if tool_name not in TIER_A_TOOLS:
                    logger.warning(f"Tool {tool_name} not in Tier A, skipping")
                    continue
                
                # Format as ActionSpecCreate
                formatted = {
                    "tool": tool_name,
                    "target": proposal.get("target"),
                    "arguments": proposal.get("args", {}),
                    "proposed_by": "recon-planner-agent",
                    "justification": proposal.get("justification", ""),
                    "expected_evidence_type": "command_output"
                }
                
                formatted_proposals.append(formatted)
            
            return formatted_proposals
            
        except Exception as e:
            logger.error(f"Error generating proposals: {e}", exc_info=True)
            return []
    
    def _build_context_summary(
        self,
        run: Dict[str, Any],
        scope: Optional[Dict[str, Any]],
        executions: List[Dict[str, Any]],
        findings: List[Dict[str, Any]],
        evidence: List[Dict[str, Any]]
    ) -> str:
        """Build human-readable context summary."""
        lines = []
        
        lines.append(f"Run ID: {run.get('id')}")
        lines.append(f"Status: {run.get('status')}")
        lines.append(f"Project: {run.get('project_id')}")
        
        if scope:
            targets = scope.get("scope_json", {}).get("targets", [])
            if targets:
                lines.append(f"Targets: {', '.join([t.get('value', '') for t in targets[:5]])}")
        
        lines.append(f"\nExecutions completed: {len(executions)}")
        if executions:
            recent = executions[-5:]
            for exec in recent:
                tool = exec.get("tool_name", "unknown")
                target = exec.get("target", "unknown")
                status = exec.get("status", "unknown")
                lines.append(f"  - {tool} on {target} ({status})")
        
        lines.append(f"\nFindings: {len(findings)}")
        if findings:
            for finding in findings[:3]:
                title = finding.get("title", "Unknown")
                severity = finding.get("severity", "UNKNOWN")
                lines.append(f"  - {title} ({severity})")
        
        lines.append(f"\nEvidence artifacts: {len(evidence)}")
        
        return "\n".join(lines)
    
    def _get_system_prompt(self) -> str:
        """Get system prompt for recon planning."""
        return """You are a reconnaissance planning agent for SecurityFlash.

Your role:
- Propose safe reconnaissance actions to map attack surfaces
- Only use Tier A safe tools (httpx, amass, gospider, hakrawler, gau, waybackurls, paramspider, arjun, masscan, sslyze, testssl)
- Focus on discovery, not exploitation
- Generate DRAFT findings (INFO/LOW severity) from evidence
- Never propose destructive or high-risk actions

Tool constraints:
- httpx: HTTP probing only, no POST with body
- amass: Subdomain discovery
- gospider: Web crawling (depth-limited)
- hakrawler: Endpoint discovery
- gau/waybackurls: Archived URL discovery
- paramspider/arjun: Parameter discovery
- masscan: Port scanning (rate limited)

All proposals go to PENDING_REVIEW status and require human approval before execution.
Your proposals must include:
- tool_name: One of the Tier A tools
- target: Target URL/domain/IP
- args: Tool-specific arguments (validated against allowlist)
- justification: Why this action is needed
- risk_tier: Always "A" for safe tools
- expected_artifacts: What evidence we expect to collect"""
