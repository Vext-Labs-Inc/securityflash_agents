"""
Runner factory for creating tool runners.

Maps tool names to runner instances.
"""
from typing import Optional
from .base import BaseRunner
from .httpx_runner import HttpxRunner
from .nmap_runner import NmapRunner
from .subfinder_runner import SubfinderRunner
from .dnsx_runner import DnsxRunner
from .katana_runner import KatanaRunner
from .ffuf_runner import FfufRunner
from .amass_runner import AmassRunner
from .neurosploit_recon_runner import NeuroSploitReconRunner
from .neurosploit_osint_runner import NeuroSploitOSINTRunner
from .neurosploit_subdomain_runner import NeuroSploitSubdomainRunner
from .neurosploit_dns_runner import NeuroSploitDNSRunner
# New security tool runners
from .nuclei_runner import NucleiRunner
from .sqlmap_runner import SqlmapRunner
from .nikto_runner import NiktoRunner
from .wpscan_runner import WpscanRunner
from .sslyze_runner import SslyzeRunner
from .testssl_runner import TestsslRunner
from .hakrawler_runner import HakrawlerRunner
from .gau_runner import GauRunner
from .gospider_runner import GospiderRunner
from .waybackurls_runner import WaybackurlsRunner
from .arjun_runner import ArjunRunner
from .paramspider_runner import ParamspiderRunner
from .masscan_runner import MasscanRunner
from .naabu_runner import NaabuRunner
from .gobuster_runner import GobusterRunner
from .dirsearch_runner import DirsearchRunner
# Advanced security tools (v14)
from .dalfox_runner import DalfoxRunner
from .commix_runner import CommixRunner
from .crlfuzz_runner import CrlfuzzRunner
from .semgrep_runner import SemgrepRunner
from .bandit_runner import BanditRunner
from .trufflehog_runner import TrufflehogRunner
from .slither_runner import SlitherRunner
from .trivy_runner import TrivyRunner
from .jwt_tool_runner import JwtToolRunner
from .kiterunner_runner import KiterunnerRunner
from .secretfinder_runner import SecretfinderRunner
from .linkfinder_runner import LinkfinderRunner
# Kali-image tools (only available on Kali agents)
from .metasploit_runner import MetasploitRunner
from .tshark_runner import TsharkRunner


class RunnerFactory:
    """Factory for creating tool runners."""

    _runners = {
        # Core reconnaissance tools
        "httpx": HttpxRunner,
        "nmap": NmapRunner,
        "subfinder": SubfinderRunner,
        "dnsx": DnsxRunner,
        "katana": KatanaRunner,
        "ffuf": FfufRunner,
        "amass": AmassRunner,
        # NeuroSploit tools
        "neurosploit_recon": NeuroSploitReconRunner,
        "neurosploit_osint": NeuroSploitOSINTRunner,
        "neurosploit_subdomain": NeuroSploitSubdomainRunner,
        "neurosploit_dns": NeuroSploitDNSRunner,
        # Vulnerability scanning
        "nuclei": NucleiRunner,
        "sqlmap": SqlmapRunner,
        "nikto": NiktoRunner,
        "wpscan": WpscanRunner,
        # SSL/TLS analysis
        "sslyze": SslyzeRunner,
        "testssl": TestsslRunner,
        # Web crawling / endpoint discovery
        "hakrawler": HakrawlerRunner,
        "gau": GauRunner,
        "gospider": GospiderRunner,
        "waybackurls": WaybackurlsRunner,
        # Parameter discovery
        "arjun": ArjunRunner,
        "paramspider": ParamspiderRunner,
        # Port scanning
        "masscan": MasscanRunner,
        "naabu": NaabuRunner,
        # Directory/file brute forcing
        "gobuster": GobusterRunner,
        "dirsearch": DirsearchRunner,
        # === Advanced security tools (v14) ===
        # XSS / injection fuzzing
        "dalfox": DalfoxRunner,
        "commix": CommixRunner,
        "crlfuzz": CrlfuzzRunner,
        # SAST / code analysis
        "semgrep": SemgrepRunner,
        "bandit": BanditRunner,
        "slither": SlitherRunner,
        # Secret detection
        "trufflehog": TrufflehogRunner,
        "secretfinder": SecretfinderRunner,
        # Supply chain scanning
        "trivy": TrivyRunner,
        # JWT testing
        "jwt_tool": JwtToolRunner,
        # API route brute-forcing
        "kiterunner": KiterunnerRunner,
        # JS endpoint extraction
        "linkfinder": LinkfinderRunner,
        # Kali-image tools
        "metasploit": MetasploitRunner,
        "tshark": TsharkRunner,
    }

    @classmethod
    def get_runner(cls, tool_name: str) -> Optional[BaseRunner]:
        """
        Get runner instance for tool.

        Args:
            tool_name: Name of the tool

        Returns:
            Runner instance or None if tool not supported
        """
        runner_class = cls._runners.get(tool_name)
        if runner_class:
            return runner_class()
        return None

    @classmethod
    def is_tool_supported(cls, tool_name: str) -> bool:
        """Check if tool has a runner implementation."""
        return tool_name in cls._runners

    @classmethod
    def get_supported_tools(cls) -> list:
        """Get list of supported tool names."""
        return list(cls._runners.keys())
