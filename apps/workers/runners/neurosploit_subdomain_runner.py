"""
NeuroSploit Subdomain Finder Runner.

Finds subdomains using CT logs and DNS brute-force.
"""
from .neurosploit_recon_runner import NeuroSploitReconRunner


class NeuroSploitSubdomainRunner(NeuroSploitReconRunner):
    """Runner for NeuroSploit Subdomain Finder."""

    def __init__(self):
        super().__init__()
        self.tool_name = "neurosploit_subdomain"

    def run(self, action_json):
        """Execute subdomain enumeration."""
        # Force recon_type to subdomain
        action_json = action_json.copy()
        if "arguments" not in action_json:
            action_json["arguments"] = {}
        action_json["arguments"]["recon_type"] = "subdomain"
        return super().run(action_json)
