"""Intel Processor — Extracts tech fingerprints and correlates with CVEs.

Runs during Phase 07 (SURFACE_MODELING) as part of the LLM reasoning phases.
Extracts technology fingerprints from httpx, wappalyzer, and nuclei output,
then calls the CVE correlation API to enrich findings and guide targeted scanning.
"""
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Set

import requests
from sqlalchemy import text as sa_text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# Patterns for extracting technology info from tool output
_TECH_PATTERNS = [
    # httpx header patterns
    re.compile(r"Server:\s*(\S+/[\d.]+)", re.IGNORECASE),
    re.compile(r"X-Powered-By:\s*(\S+/[\d.]+)", re.IGNORECASE),
    re.compile(r"X-AspNet-Version:\s*([\d.]+)", re.IGNORECASE),
    # Version string patterns
    re.compile(r"(nginx/[\d.]+)", re.IGNORECASE),
    re.compile(r"(Apache/[\d.]+)", re.IGNORECASE),
    re.compile(r"(PHP/[\d.]+)", re.IGNORECASE),
    re.compile(r"(OpenSSH[_ ][\d.]+)", re.IGNORECASE),
    re.compile(r"(OpenSSL/[\d.]+[a-z]?)", re.IGNORECASE),
    re.compile(r"(WordPress[\s/][\d.]+)", re.IGNORECASE),
    re.compile(r"(jQuery[\s/][\d.]+)", re.IGNORECASE),
    re.compile(r"(Express[\s/][\d.]+)", re.IGNORECASE),
    re.compile(r"(Django[\s/][\d.]+)", re.IGNORECASE),
    re.compile(r"(Laravel[\s/][\d.]+)", re.IGNORECASE),
    re.compile(r"(Rails[\s/][\d.]+)", re.IGNORECASE),
    re.compile(r"(Tomcat/[\d.]+)", re.IGNORECASE),
    re.compile(r"(Grafana[\s/]v?[\d.]+)", re.IGNORECASE),
    re.compile(r"(Jenkins[\s/][\d.]+)", re.IGNORECASE),
    re.compile(r"(MySQL[\s/][\d.]+)", re.IGNORECASE),
    re.compile(r"(PostgreSQL[\s/][\d.]+)", re.IGNORECASE),
    re.compile(r"(Redis[\s/][\d.]+)", re.IGNORECASE),
]

# Nuclei tech-detect template tags → normalized tech names
_NUCLEI_TECH_MAP = {
    "nginx": "nginx",
    "apache": "apache",
    "iis": "iis",
    "tomcat": "tomcat",
    "wordpress": "wordpress",
    "drupal": "drupal",
    "joomla": "joomla",
    "php": "php",
    "asp": "asp",
    "node": "node.js",
    "express": "express",
    "django": "django",
    "flask": "flask",
    "laravel": "laravel",
    "spring": "spring",
    "react": "react",
    "angular": "angular",
    "vue": "vue",
    "jquery": "jquery",
    "grafana": "grafana",
    "jenkins": "jenkins",
    "gitlab": "gitlab",
    "elasticsearch": "elasticsearch",
    "mongodb": "mongodb",
    "redis": "redis",
    "mysql": "mysql",
    "postgresql": "postgresql",
    "rabbitmq": "rabbitmq",
    "kafka": "kafka",
}


class IntelProcessor:
    """Processes tool output to extract tech fingerprints and correlate CVEs."""

    def __init__(self):
        self.api_url = os.getenv(
            "CONTROL_PLANE_INTERNAL_URL",
            "http://vext-api.vext.svc.cluster.local:8000",
        )
        self.internal_token = os.getenv("INTERNAL_SERVICE_TOKEN", "")
        self._headers = {
            "X-Internal-Token": self.internal_token,
            "Content-Type": "application/json",
        }

    def extract_tech_fingerprints(
        self,
        db: Session,
        run_id: str,
    ) -> List[str]:
        """
        Extract technology fingerprints from completed tool outputs for a run.

        Parses stdout from: httpx, nuclei (tech-detect), naabu, sslyze, testssl.
        Returns deduplicated list of "product/version" strings.
        """
        techs: Set[str] = set()

        # Query completed tasks — swarm_tasks_v2 has no stdout/output_json columns,
        # so we use output_artifacts (JSONB) and input_params for context
        rows = db.execute(
            sa_text("""
                SELECT command_id, CAST(output_artifacts AS TEXT),
                       CAST(input_params AS TEXT)
                FROM swarm_tasks_v2
                WHERE run_id = :run_id
                  AND status IN ('SUCCESS', 'COMPLETED', 'SUCCEEDED')
                  AND output_artifacts IS NOT NULL
            """),
            {"run_id": run_id},
        ).fetchall()

        for row in rows:
            command_id = row[0] or ""
            output_text = row[1] or ""
            input_text = row[2] or ""
            combined_text = f"{output_text} {input_text}"

            # Extract from output artifacts using regex patterns
            for pattern in _TECH_PATTERNS:
                for match in pattern.finditer(combined_text):
                    tech_str = match.group(1).strip()
                    if tech_str:
                        techs.add(self._normalize_tech(tech_str))

            # Try to parse output_artifacts as JSON for structured data
            if command_id in ("web.dast_scan", "nuclei"):
                techs.update(self._parse_nuclei_tech(output_text))

            if command_id in ("api.endpoint_probe", "web.httpx"):
                techs.update(self._parse_httpx_tech(output_text))

        # Also check findings for tech mentions
        finding_rows = db.execute(
            sa_text("""
                SELECT title, description_md
                FROM findings
                WHERE run_id = :run_id
                  AND validation_status != 'FALSE_POSITIVE'
            """),
            {"run_id": run_id},
        ).fetchall()

        for row in finding_rows:
            title = row[0] or ""
            desc = row[1] or ""
            combined = f"{title} {desc}"
            for pattern in _TECH_PATTERNS:
                for match in pattern.finditer(combined):
                    tech_str = match.group(1).strip()
                    if tech_str:
                        techs.add(self._normalize_tech(tech_str))

        result = sorted(techs)
        logger.info(
            "Extracted %d tech fingerprints from run %s: %s",
            len(result), run_id, ", ".join(result[:10]),
        )
        return result

    def correlate_cves(
        self,
        technologies: List[str],
    ) -> List[Dict[str, Any]]:
        """Call the CVE correlation API endpoint."""
        if not technologies:
            return []

        try:
            resp = requests.post(
                f"{self.api_url}/api/v1/internal/cve/correlate",
                json={"technologies": technologies},
                headers=self._headers,
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
            matches = data.get("matches", [])
            logger.info("CVE correlation returned %d matches for %d techs", len(matches), len(technologies))
            return matches
        except Exception as exc:
            logger.warning("CVE correlation API call failed: %s", exc)
            return []

    def enrich_findings(
        self,
        run_id: str,
        technologies: List[str],
    ) -> int:
        """Call the CVE enrichment API to update findings with CVE data."""
        if not technologies:
            return 0

        try:
            resp = requests.post(
                f"{self.api_url}/api/v1/internal/cve/enrich",
                json={"run_id": run_id, "technologies": technologies},
                headers=self._headers,
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            count = data.get("findings_enriched", 0)
            logger.info("Enriched %d findings with CVE data for run %s", count, run_id)
            return count
        except Exception as exc:
            logger.warning("CVE enrichment API call failed for run %s: %s", run_id, exc)
            return 0

    def build_cve_intelligence(
        self,
        cve_matches: List[Dict[str, Any]],
    ) -> str:
        """
        Build a text summary of CVE intelligence for injection into the strategist prompt.

        Returns a formatted string suitable for inclusion in LLM context.
        """
        if not cve_matches:
            return ""

        lines = ["## CVE Intelligence from Tech Fingerprints\n"]

        # Group by severity
        by_severity: Dict[str, List[Dict]] = {}
        for m in cve_matches:
            sev = m.get("severity", "UNKNOWN")
            if sev not in by_severity:
                by_severity[sev] = []
            by_severity[sev].append(m)

        for sev in ("CRITICAL", "HIGH", "MEDIUM", "LOW"):
            items = by_severity.get(sev, [])
            if not items:
                continue
            lines.append(f"### {sev} ({len(items)} CVEs)")
            for item in items[:5]:
                product = item.get("matched_product", "unknown")
                version = item.get("matched_version", "?")
                cve_id = item.get("cve_id", "")
                score = item.get("cvss_score", "?")
                desc = (item.get("description", "") or "")[:200]
                lines.append(f"- **{cve_id}** ({product}/{version}, CVSS {score}): {desc}")
            if len(items) > 5:
                lines.append(f"  ... and {len(items) - 5} more")
            lines.append("")

        total = len(cve_matches)
        critical = len(by_severity.get("CRITICAL", []))
        high = len(by_severity.get("HIGH", []))
        lines.append(
            f"**Summary**: {total} CVEs found ({critical} critical, {high} high). "
            "Prioritize exploitation of critical CVEs with known public exploits."
        )

        return "\n".join(lines)

    def process_phase_07(
        self,
        db: Session,
        run_id: str,
    ) -> Dict[str, Any]:
        """
        Full Phase 07 intel processing pipeline.

        1. Extract tech fingerprints from completed tasks
        2. Correlate with NVD CVE database
        3. Enrich existing findings with CVE data
        4. Build intelligence summary for strategist

        Returns dict with tech_fingerprints, cve_matches, findings_enriched, intelligence_summary.
        """
        techs = self.extract_tech_fingerprints(db, run_id)
        if not techs:
            logger.info("No tech fingerprints found for run %s, skipping CVE correlation", run_id)
            return {
                "tech_fingerprints": [],
                "cve_matches": [],
                "findings_enriched": 0,
                "intelligence_summary": "",
            }

        cve_matches = self.correlate_cves(techs)
        enriched = self.enrich_findings(run_id, techs)
        intelligence = self.build_cve_intelligence(cve_matches)

        return {
            "tech_fingerprints": techs,
            "cve_matches": cve_matches,
            "findings_enriched": enriched,
            "intelligence_summary": intelligence,
        }

    # --- Internal helpers ---

    def _normalize_tech(self, tech: str) -> str:
        """Normalize technology string: 'Apache/2.4.41' → 'apache/2.4.41'."""
        tech = tech.strip().lower()
        # Normalize separators
        tech = tech.replace(" ", "/", 1) if "/" not in tech else tech
        # Remove trailing noise
        tech = re.sub(r"[()]", "", tech)
        return tech

    def _parse_nuclei_tech(self, output_json: Any) -> Set[str]:
        """Parse nuclei JSON output for tech-detect template results."""
        techs: Set[str] = set()
        if isinstance(output_json, str):
            try:
                output_json = json.loads(output_json)
            except (json.JSONDecodeError, TypeError):
                return techs

        items = output_json if isinstance(output_json, list) else [output_json]
        for item in items:
            if not isinstance(item, dict):
                continue
            template_id = (item.get("template-id") or item.get("templateID") or "").lower()
            tags = item.get("tags", [])
            if isinstance(tags, str):
                tags = [t.strip() for t in tags.split(",")]

            # Check for tech-detect templates
            if "tech" in template_id or any(t in _NUCLEI_TECH_MAP for t in tags):
                extracted = item.get("extracted-results") or item.get("matched-at") or ""
                for pattern in _TECH_PATTERNS:
                    for match in pattern.finditer(str(extracted)):
                        techs.add(self._normalize_tech(match.group(1)))

                # Also map template tags to tech names
                for tag in tags:
                    tag_lower = tag.lower()
                    if tag_lower in _NUCLEI_TECH_MAP:
                        techs.add(_NUCLEI_TECH_MAP[tag_lower])

        return techs

    def _parse_httpx_tech(self, output_json: Any) -> Set[str]:
        """Parse httpx JSON output for technology headers."""
        techs: Set[str] = set()
        if isinstance(output_json, str):
            try:
                output_json = json.loads(output_json)
            except (json.JSONDecodeError, TypeError):
                return techs

        items = output_json if isinstance(output_json, list) else [output_json]
        for item in items:
            if not isinstance(item, dict):
                continue

            # httpx tech field
            tech_list = item.get("tech") or item.get("technologies") or []
            if isinstance(tech_list, str):
                tech_list = [tech_list]
            for t in tech_list:
                techs.add(self._normalize_tech(t))

            # Server header
            server = item.get("webserver") or ""
            if server:
                techs.add(self._normalize_tech(server))

        return techs
