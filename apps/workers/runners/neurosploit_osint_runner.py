"""
NeuroSploit OSINT Collector Runner.

Collects OSINT data: IP resolution, tech detection, email patterns.
"""
from .neurosploit_recon_runner import NeuroSploitReconRunner


class NeuroSploitOSINTRunner(NeuroSploitReconRunner):
    """Runner for NeuroSploit OSINT Collector."""

    def __init__(self):
        super().__init__()
        self.tool_name = "neurosploit_osint"

    def run(self, action_json):
        """Execute OSINT collection."""
        # Force recon_type to osint
        action_json = action_json.copy()
        if "arguments" not in action_json:
            action_json["arguments"] = {}
        action_json["arguments"]["recon_type"] = "osint"
        return super().run(action_json)
