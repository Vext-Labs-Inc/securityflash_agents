"""
NeuroSploit Adapter - Integrates NeuroSploit framework with SecurityFlash agents.

This adapter allows SecurityFlash agents to use NeuroSploit's AI-powered
reconnaissance and penetration testing capabilities.

Reference: https://github.com/CyberSecurityUP/NeuroSploit
"""
import os
import json
import subprocess
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

# NeuroSploit configuration
NEUROSPLOIT_PATH = os.getenv("NEUROSPLOIT_PATH", "/opt/neurosploit")
NEUROSPLOIT_PYTHON = os.getenv("NEUROSPLOIT_PYTHON", "python3")
NEUROSPLOIT_ENABLED = os.getenv("NEUROSPLOIT_ENABLED", "false").lower() == "true"


class NeuroSploitAdapter:
    """
    Adapter for NeuroSploit framework.
    
    Provides methods to:
    - Run NeuroSploit reconnaissance
    - Generate action proposals using NeuroSploit agents
    - Integrate with SecurityFlash action spec workflow
    """

    def __init__(self):
        self.neurosploit_path = Path(NEUROSPLOIT_PATH)
        self.neurosploit_script = self.neurosploit_path / "neurosploit.py"
        self.enabled = NEUROSPLOIT_ENABLED and self._check_installed()

    def _check_installed(self) -> bool:
        """Check if NeuroSploit is installed."""
        if not self.neurosploit_script.exists():
            logger.warning(f"NeuroSploit not found at {self.neurosploit_script}")
            return False
        return True

    def propose_actionspecs(
        self,
        module_name: str,
        target: str,
        context: Dict[str, Any],
        max_proposals: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Propose ActionSpecs using NeuroSploit.
        
        Maps NeuroSploit modules to SecurityFlash tools:
        - recon_subdomain -> neurosploit_subdomain
        - recon_webscan -> neurosploit_recon (or httpx/katana)
        - recon_fuzz -> ffuf
        - recon_osint -> neurosploit_osint
        - recon_dns -> neurosploit_dns
        
        Args:
            module_name: NeuroSploit module name
            target: Target domain/URL
            context: Run context (scope, evidence, etc.)
            max_proposals: Maximum proposals to generate
        
        Returns:
            List of ActionSpec proposal dicts
        """
        if not self.enabled:
            logger.debug("NeuroSploit adapter disabled or not installed")
            return []

        proposals = []

        # Map NeuroSploit modules to SecurityFlash tools
        module_to_tool = {
            "recon_subdomain": "amass",
            "recon_webscan": "httpx",
            "recon_fuzz": "paramspider",
            "recon_osint": "gau",
            "recon_dns": "amass",
            "recon_full": "gospider",
        }

        tool_name = module_to_tool.get(module_name)
        if not tool_name:
            logger.warning(f"Unknown NeuroSploit module: {module_name}")
            return []

        # Generate proposals based on module
        # Note: Proposals must match the format expected by agent_worker.py
        # Format: {"tool_name": str, "target": str, "args": dict, "justification": str, ...}
        if module_name == "recon_subdomain":
            proposals.append({
                "tool_name": "amass",
                "target": target,
                "args": {"domain": target},
                "justification": f"Enumerate subdomains for {target} using amass",
                "risk_tier": "A",
                "expected_artifacts": ["amass_results.json"],
                "correlation_id": f"amass-{target}"
            })

        elif module_name == "recon_webscan":
            proposals.append({
                "tool_name": "httpx",
                "target": target,
                "args": {"url": target, "timeout": 10},
                "justification": f"Probe HTTP endpoints for {target} using httpx",
                "risk_tier": "A",
                "expected_artifacts": ["httpx_output.json"],
                "correlation_id": f"httpx-{target}"
            })

        elif module_name == "recon_fuzz":
            proposals.append({
                "tool_name": "paramspider",
                "target": target,
                "args": {"target": target},
                "justification": f"Discover parameterized URLs for {target} using paramspider",
                "risk_tier": "A",
                "expected_artifacts": ["paramspider_output.txt"],
                "correlation_id": f"paramspider-{target}"
            })

        elif module_name == "recon_osint":
            proposals.append({
                "tool_name": "gau",
                "target": target,
                "args": {"target": target},
                "justification": f"Collect archived URLs for {target} using gau",
                "risk_tier": "A",
                "expected_artifacts": ["gau_output.txt"],
                "correlation_id": f"gau-{target}"
            })

        elif module_name == "recon_dns":
            proposals.append({
                "tool_name": "amass",
                "target": target,
                "args": {"domain": target},
                "justification": f"Enumerate subdomains for {target} using amass",
                "risk_tier": "A",
                "expected_artifacts": ["amass_results.json"],
                "correlation_id": f"amass-{target}"
            })

        elif module_name == "recon_full":
            proposals.append({
                "tool_name": "gospider",
                "target": target,
                "args": {"target": target, "depth": 2},
                "justification": f"Crawl endpoints for {target} using gospider",
                "risk_tier": "A",
                "expected_artifacts": ["gospider_output.txt"],
                "correlation_id": f"gospider-{target}"
            })

        return proposals[:max_proposals]

    def run_recon(self, target: str, recon_type: str = "full") -> Dict[str, Any]:
        """
        Run NeuroSploit reconnaissance directly.
        
        Args:
            target: Target domain/URL
            recon_type: Type of recon (full, osint, subdomain, dns)
        
        Returns:
            Dict with results
        """
        if not self.enabled:
            return {"success": False, "error": "NeuroSploit not available"}

        try:
            cmd = [NEUROSPLOIT_PYTHON, str(self.neurosploit_script), "--recon", target]
            
            result = subprocess.run(
                cmd,
                cwd=self.neurosploit_path,
                capture_output=True,
                text=True,
                timeout=600
            )

            # Find results
            results_dir = self.neurosploit_path / "results"
            context_files = sorted(
                results_dir.glob("context_*.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True
            ) if results_dir.exists() else []

            context_data = None
            if context_files:
                with open(context_files[0], 'r') as f:
                    context_data = json.load(f)

            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "exit_code": result.returncode,
                "context": context_data
            }
        except Exception as e:
            logger.error(f"Error running NeuroSploit recon: {e}", exc_info=True)
            return {"success": False, "error": str(e)}


# Singleton instance
_adapter_instance: Optional[NeuroSploitAdapter] = None


def get_neurosploit_adapter() -> NeuroSploitAdapter:
    """Get singleton NeuroSploit adapter instance."""
    global _adapter_instance
    if _adapter_instance is None:
        _adapter_instance = NeuroSploitAdapter()
    return _adapter_instance
