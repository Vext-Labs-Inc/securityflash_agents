"""
NeuroSploit Recon Runner - Integrates NeuroSploit reconnaissance tools.

Supports:
- OSINT Collector
- Subdomain Finder
- DNS Enumerator
- Full Recon Runner
"""
import json
import subprocess
import os
import tempfile
from typing import Dict, Any, List
from pathlib import Path
import logging

from .base import BaseRunner, ToolResult

logger = logging.getLogger(__name__)


class NeuroSploitReconRunner(BaseRunner):
    """Runner for NeuroSploit reconnaissance tools."""

    def __init__(self):
        super().__init__(
            tool_name="neurosploit_recon",
            max_runtime_sec=0,  # Unlimited
            output_cap_kb=1000
        )
        self.neurosploit_path = os.getenv("NEUROSPLOIT_PATH", "/opt/neurosploit")
        self.neurosploit_python = os.getenv("NEUROSPLOIT_PYTHON", "python3")

    def _check_neurosploit_installed(self) -> bool:
        """Check if NeuroSploit is installed."""
        neurosploit_script = Path(self.neurosploit_path) / "neurosploit.py"
        return neurosploit_script.exists()

    def _run_neurosploit_recon(self, target: str, recon_type: str = "full") -> Dict[str, Any]:
        """
        Run NeuroSploit reconnaissance.
        
        Args:
            target: Target domain or URL
            recon_type: Type of recon (full, osint, subdomain, dns)
        
        Returns:
            Dict with stdout, stderr, exit_code
        """
        if not self._check_neurosploit_installed():
            return {
                "success": False,
                "stdout": "",
                "stderr": "NeuroSploit not installed. Set NEUROSPLOIT_PATH or install NeuroSploit.",
                "exit_code": 1
            }

        neurosploit_script = Path(self.neurosploit_path) / "neurosploit.py"
        
        # Build command based on recon type
        if recon_type == "full":
            cmd = [self.neurosploit_python, str(neurosploit_script), "--recon", target]
        elif recon_type == "osint":
            # Use OSINT collector module
            cmd = [self.neurosploit_python, str(neurosploit_script), "--target", target, "-r", "osint_collector"]
        elif recon_type == "subdomain":
            # Use subdomain finder
            cmd = [self.neurosploit_python, str(neurosploit_script), "--target", target, "-r", "subdomain_finder"]
        elif recon_type == "dns":
            # Use DNS enumerator
            cmd = [self.neurosploit_python, str(neurosploit_script), "--target", target, "-r", "dns_enumerator"]
        else:
            cmd = [self.neurosploit_python, str(neurosploit_script), "--recon", target]

        try:
            # Set working directory to NeuroSploit directory
            result = subprocess.run(
                cmd,
                cwd=self.neurosploit_path,
                capture_output=True,
                text=True,
                timeout=self.effective_timeout
            )

            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "exit_code": result.returncode
            }
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "stdout": "",
                "stderr": f"NeuroSploit recon timed out after {self.max_runtime_sec} seconds",
                "exit_code": 124
            }
        except Exception as e:
            return {
                "success": False,
                "stdout": "",
                "stderr": f"Error running NeuroSploit: {str(e)}",
                "exit_code": 1
            }

    def _find_recon_results(self, target: str) -> List[Dict[str, Any]]:
        """
        Find NeuroSploit recon results files.
        
        Returns:
            List of artifact dicts
        """
        artifacts = []
        results_dir = Path(self.neurosploit_path) / "results"
        
        if not results_dir.exists():
            return artifacts

        # Look for context files (context_*.json, context_*.txt)
        # Sort by modification time, get most recent
        context_files = sorted(
            results_dir.glob("context_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )

        if context_files:
            # Read most recent context file
            latest_context = context_files[0]
            try:
                with open(latest_context, 'r') as f:
                    context_data = json.load(f)
                
                artifacts.append(
                    self._create_artifact(
                        filename=f"neurosploit_context_{target.replace('.', '_').replace('/', '_')}.json",
                        content=json.dumps(context_data, indent=2),
                        mime_type="application/json"
                    )
                )
            except Exception as e:
                logger.warning(f"Failed to read context file: {e}")

        # Also look for text context files
        context_txt_files = sorted(
            results_dir.glob("context_*.txt"),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )

        if context_txt_files:
            latest_txt = context_txt_files[0]
            try:
                with open(latest_txt, 'r') as f:
                    txt_content = f.read()
                
                artifacts.append(
                    self._create_artifact(
                        filename=f"neurosploit_context_{target.replace('.', '_').replace('/', '_')}.txt",
                        content=txt_content,
                        mime_type="text/plain"
                    )
                )
            except Exception as e:
                logger.warning(f"Failed to read text context file: {e}")

        return artifacts

    def run(self, action_json: Dict[str, Any]) -> ToolResult:
        """
        Execute NeuroSploit reconnaissance.
        
        Expected action_json:
        {
            "tool": "neurosploit_recon",
            "arguments": {
                "recon_type": "full" | "osint" | "subdomain" | "dns",
                "target": "example.com"
            },
            "target": "example.com"
        }
        """
        import time
        start_time = time.time()

        target = action_json.get("target") or action_json.get("arguments", {}).get("target")
        if not target:
            return ToolResult(
                success=False,
                stdout="",
                stderr="No target provided",
                exit_code=1,
                artifacts=[],
                execution_time_sec=0.0,
                error_message="Missing target"
            )

        recon_type = action_json.get("arguments", {}).get("recon_type", "full")

        # Run NeuroSploit recon
        result = self._run_neurosploit_recon(target, recon_type)
        execution_time = time.time() - start_time

        # Find and include results artifacts
        artifacts = self._find_recon_results(target)

        # Build summary output
        if result["success"]:
            stdout = f"""NeuroSploit Recon Results:
Target: {target}
Recon Type: {recon_type}
Status: Success
Execution Time: {execution_time:.2f}s

{result['stdout']}

Results saved to artifacts.
"""
        else:
            stdout = f"""NeuroSploit Recon Results:
Target: {target}
Recon Type: {recon_type}
Status: Failed
Error: {result['stderr']}
"""

        return ToolResult(
            success=result["success"],
            stdout=self._cap_output(stdout),
            stderr=result["stderr"],
            exit_code=result["exit_code"],
            artifacts=artifacts,
            execution_time_sec=execution_time,
            error_message=result["stderr"] if not result["success"] else None
        )
