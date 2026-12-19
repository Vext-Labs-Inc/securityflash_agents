"""Intelligence aggregator for VEXT threat intelligence layer.

Orchestrates all available intel clients in parallel, aggregates results,
and formats them for injection into agent mission briefs. Supports
Redis-backed caching with 6-hour TTL.
"""

import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_REDIS_CACHE_TTL = 21600  # 6 hours
_MAX_BRIEF_BYTES = 4096   # 4KB cap for agent mission brief
_THREAD_TIMEOUT = 30      # Max seconds per intel source


class IntelligenceAggregator:
    """Orchestrates all threat intelligence clients and aggregates results."""

    def __init__(self, redis_client: Any = None) -> None:
        self._redis = redis_client
        self._clients: Dict[str, Any] = {}
        self._init_clients()

    def _init_clients(self) -> None:
        """Initialize only clients whose API keys are available."""
        # Lazy imports to avoid import errors if requests isn't available
        try:
            from .shodan_client import ShodanIntelClient
            client = ShodanIntelClient()
            if client.enabled:
                self._clients["shodan"] = client
        except Exception as exc:
            logger.debug("Shodan client init failed: %s", exc)

        try:
            from .censys_client import CensysIntelClient
            client = CensysIntelClient()
            if client.enabled:
                self._clients["censys"] = client
        except Exception as exc:
            logger.debug("Censys client init failed: %s", exc)

        try:
            from .greynoise_client import GreyNoiseClient
            client = GreyNoiseClient()
            if client.enabled:
                self._clients["greynoise"] = client
        except Exception as exc:
            logger.debug("GreyNoise client init failed: %s", exc)

        try:
            from .securitytrails_client import SecurityTrailsClient
            client = SecurityTrailsClient()
            if client.enabled:
                self._clients["securitytrails"] = client
        except Exception as exc:
            logger.debug("SecurityTrails client init failed: %s", exc)

        try:
            from .github_search_client import GitHubSearchClient
            client = GitHubSearchClient()
            # GitHub client is always enabled (works without token)
            self._clients["github"] = client
        except Exception as exc:
            logger.debug("GitHub client init failed: %s", exc)

        try:
            from .exploit_db_client import ExploitDBClient
            # ExploitDB needs no API key
            self._clients["exploitdb"] = ExploitDBClient()
        except Exception as exc:
            logger.debug("ExploitDB client init failed: %s", exc)

        if not self._clients:
            logger.info("IntelligenceAggregator: no intel clients available (no API keys configured)")
        else:
            logger.info(
                "IntelligenceAggregator: %d clients active: %s",
                len(self._clients),
                ", ".join(self._clients.keys()),
            )

    def _collect_shodan(self, domain: str, ips: List[str]) -> Dict:
        client = self._clients["shodan"]
        result: Dict[str, Any] = {}
        dns = client.dns_resolve([domain])
        if dns:
            result["dns_resolution"] = dns
            if not ips:
                resolved_ip = dns.get(domain)
                if resolved_ip:
                    ips = [resolved_ip]
        for ip in ips[:3]:  # Limit to avoid rate limit exhaustion
            host = client.host_lookup(ip)
            if host:
                result.setdefault("hosts", []).append({
                    "ip": ip,
                    "ports": host.get("ports", []),
                    "os": host.get("os"),
                    "org": host.get("org"),
                    "vulns": host.get("vulns", []),
                })
        exploits = client.exploits_search(domain)
        if exploits:
            result["exploits"] = exploits[:5]
        return result

    def _collect_censys(self, domain: str, ips: List[str]) -> Dict:
        client = self._clients["censys"]
        result: Dict[str, Any] = {}
        hosts = client.search_hosts(domain, limit=5)
        if hosts:
            result["hosts"] = hosts[:5]
        certs = client.search_certificates(domain)
        if certs:
            result["certificates"] = certs[:5]
        for ip in ips[:2]:
            detail = client.get_host(ip)
            if detail:
                result.setdefault("host_details", []).append(detail)
        return result

    def _collect_greynoise(self, ips: List[str]) -> Dict:
        client = self._clients["greynoise"]
        result: Dict[str, Any] = {"ip_intel": []}
        for ip in ips[:5]:
            check = client.quick_check(ip)
            if check:
                result["ip_intel"].append(check)
        return result

    def _collect_securitytrails(self, domain: str) -> Dict:
        client = self._clients["securitytrails"]
        result: Dict[str, Any] = {}
        info = client.domain_info(domain)
        if info:
            result["domain_info"] = info
        subs = client.subdomains(domain)
        if subs:
            result["subdomains"] = subs[:50]
        whois_data = client.whois(domain)
        if whois_data:
            result["whois"] = whois_data
        associated = client.associated_domains(domain)
        if associated:
            result["associated_domains"] = associated[:20]
        return result

    def _collect_github(self, domain: str) -> Dict:
        client = self._clients["github"]
        result: Dict[str, Any] = {}
        secrets = client.search_secrets(domain)
        if secrets:
            result["potential_secrets"] = secrets[:10]
        configs = client.search_config_files(domain)
        if configs:
            result["config_files"] = configs[:10]
        return result

    def _collect_exploitdb(self, domain: str) -> Dict:
        client = self._clients["exploitdb"]
        results = client.search(domain, limit=10)
        return {"exploits": results} if results else {}

    def enrich_target(self, domain: str, ips: Optional[List[str]] = None) -> Dict:
        """Enrich a target by querying all available intel sources in parallel.

        Args:
            domain: Target domain name.
            ips: Optional list of known IP addresses for the target.

        Returns:
            Aggregated intelligence dict keyed by source name.
        """
        if ips is None:
            ips = []

        enrichment: Dict[str, Any] = {
            "domain": domain,
            "ips": ips,
            "sources": {},
            "timestamp": time.time(),
        }

        if not self._clients:
            logger.info("No intel clients available, returning empty enrichment")
            return enrichment

        # Map source name -> callable
        tasks: Dict[str, Any] = {}
        if "shodan" in self._clients:
            tasks["shodan"] = lambda: self._collect_shodan(domain, ips)
        if "censys" in self._clients:
            tasks["censys"] = lambda: self._collect_censys(domain, ips)
        if "greynoise" in self._clients and ips:
            tasks["greynoise"] = lambda: self._collect_greynoise(ips)
        if "securitytrails" in self._clients:
            tasks["securitytrails"] = lambda: self._collect_securitytrails(domain)
        if "github" in self._clients:
            tasks["github"] = lambda: self._collect_github(domain)
        if "exploitdb" in self._clients:
            tasks["exploitdb"] = lambda: self._collect_exploitdb(domain)

        with ThreadPoolExecutor(max_workers=min(len(tasks), 6)) as pool:
            futures = {
                pool.submit(fn): name
                for name, fn in tasks.items()
            }
            for future in as_completed(futures, timeout=_THREAD_TIMEOUT + 5):
                name = futures[future]
                try:
                    data = future.result(timeout=_THREAD_TIMEOUT)
                    if data:
                        enrichment["sources"][name] = data
                except Exception as exc:
                    logger.warning("Intel source %s failed: %s", name, exc)

        return enrichment

    def format_for_agent(self, enrichment: Dict) -> str:
        """Format enrichment data as a human-readable brief for agent consumption.

        Output is capped at 4KB to fit within agent context windows.
        """
        if not enrichment.get("sources"):
            return ""

        lines = [f"=== THREAT INTELLIGENCE: {enrichment.get('domain', 'unknown')} ===\n"]

        sources = enrichment["sources"]

        # Shodan summary
        if "shodan" in sources:
            shodan = sources["shodan"]
            lines.append("[SHODAN]")
            for host in shodan.get("hosts", []):
                ports = ", ".join(str(p) for p in host.get("ports", [])[:15])
                vulns = ", ".join(host.get("vulns", [])[:5])
                lines.append(f"  {host['ip']}: ports=[{ports}] org={host.get('org', '?')}")
                if vulns:
                    lines.append(f"    CVEs: {vulns}")
            for exp in shodan.get("exploits", [])[:3]:
                lines.append(f"  Exploit: {exp.get('description', '')[:80]}")
            lines.append("")

        # Censys summary
        if "censys" in sources:
            censys = sources["censys"]
            lines.append("[CENSYS]")
            lines.append(f"  Hosts found: {len(censys.get('hosts', []))}")
            lines.append(f"  Certificates: {len(censys.get('certificates', []))}")
            lines.append("")

        # GreyNoise
        if "greynoise" in sources:
            gn = sources["greynoise"]
            lines.append("[GREYNOISE]")
            for entry in gn.get("ip_intel", []):
                lines.append(
                    f"  {entry['ip']}: {entry.get('classification', 'unknown')} "
                    f"noise={entry.get('noise', False)}"
                )
            lines.append("")

        # SecurityTrails
        if "securitytrails" in sources:
            st = sources["securitytrails"]
            lines.append("[SECURITYTRAILS]")
            subs = st.get("subdomains", [])
            if subs:
                lines.append(f"  Subdomains ({len(subs)}): {', '.join(subs[:10])}")
                if len(subs) > 10:
                    lines.append(f"    ... and {len(subs) - 10} more")
            assoc = st.get("associated_domains", [])
            if assoc:
                lines.append(f"  Associated: {', '.join(assoc[:5])}")
            lines.append("")

        # GitHub
        if "github" in sources:
            gh = sources["github"]
            lines.append("[GITHUB OSINT]")
            for item in gh.get("potential_secrets", [])[:5]:
                lines.append(f"  Secret? {item['repository']}:{item['path']}")
            for item in gh.get("config_files", [])[:3]:
                lines.append(f"  Config: {item['repository']}:{item['path']}")
            lines.append("")

        # ExploitDB
        if "exploitdb" in sources:
            edb = sources["exploitdb"]
            lines.append("[EXPLOITDB]")
            for exp in edb.get("exploits", [])[:5]:
                lines.append(f"  {exp.get('id', '?')}: {exp.get('description', '')[:80]}")
            lines.append("")

        brief = "\n".join(lines)
        # Enforce 4KB cap
        if len(brief.encode("utf-8")) > _MAX_BRIEF_BYTES:
            brief = brief.encode("utf-8")[:_MAX_BRIEF_BYTES].decode("utf-8", errors="ignore")
            brief = brief.rsplit("\n", 1)[0] + "\n[... truncated to 4KB ...]"
        return brief

    def cache_results(self, run_id: str, results: Dict) -> None:
        """Cache enrichment results in Redis with 6-hour TTL."""
        if not self._redis:
            logger.debug("No Redis client, skipping cache write for run %s", run_id)
            return
        key = f"intel:enrichment:{run_id}"
        try:
            self._redis.setex(key, _REDIS_CACHE_TTL, json.dumps(results, default=str))
        except Exception as exc:
            logger.warning("Failed to cache intel results for run %s: %s", run_id, exc)

    def get_cached(self, run_id: str) -> Optional[Dict]:
        """Retrieve cached enrichment results from Redis."""
        if not self._redis:
            return None
        key = f"intel:enrichment:{run_id}"
        try:
            raw = self._redis.get(key)
            if raw:
                return json.loads(raw)
        except Exception as exc:
            logger.warning("Failed to read cached intel for run %s: %s", run_id, exc)
        return None
