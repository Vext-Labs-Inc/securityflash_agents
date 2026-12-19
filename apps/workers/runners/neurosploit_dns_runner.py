"""
NeuroSploit DNS Enumerator Runner.

Enumerates DNS records: A, AAAA, MX, NS, TXT, CNAME.
"""
from .neurosploit_recon_runner import NeuroSploitReconRunner


class NeuroSploitDNSRunner(NeuroSploitReconRunner):
    """Runner for NeuroSploit DNS Enumerator."""

    def __init__(self):
        super().__init__()
        self.tool_name = "neurosploit_dns"

    def run(self, action_json):
        """Execute DNS enumeration."""
        # Force recon_type to dns
        action_json = action_json.copy()
        if "arguments" not in action_json:
            action_json["arguments"] = {}
        action_json["arguments"]["recon_type"] = "dns"
        return super().run(action_json)
