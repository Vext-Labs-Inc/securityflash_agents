"""
Exploit Chain Assembler — Detects and records vulnerability chains.

Analyzes findings from a run to identify combinations that create
higher-impact attack paths:
- IDOR + PII exposure = data breach
- XSS + no HttpOnly = session hijacking
- SQLi + file read = source code leak
- SSRF + cloud metadata = IAM credential theft
- Open redirect + OAuth = token theft
"""
import logging
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy import text as sa_text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# Chain pattern definitions: (name, steps_matcher, severity, impact_template)
# steps_matcher is a list of vuln type prefixes that form a chain
CHAIN_PATTERNS: List[Dict[str, Any]] = [
    {
        "name": "Data Breach via IDOR",
        "required_types": [["idor", "broken_object"], ["pii", "data_exposure", "excessive_data"]],
        "severity": "CRITICAL",
        "impact": "IDOR allows unauthorized access to user records containing PII, enabling mass data extraction.",
    },
    {
        "name": "Session Hijacking via XSS",
        "required_types": [["xss"], ["missing_httponly", "insecure_cookie", "session"]],
        "severity": "CRITICAL",
        "impact": "XSS combined with missing HttpOnly cookie flag enables session token theft and account takeover.",
    },
    {
        "name": "Source Code Leak via SQLi",
        "required_types": [["sqli", "sql_injection"], ["file_read", "lfi", "path_traversal"]],
        "severity": "CRITICAL",
        "impact": "SQL injection with file read capability exposes application source code and configuration.",
    },
    {
        "name": "Cloud Credential Theft via SSRF",
        "required_types": [["ssrf"], ["cloud_metadata", "aws_credential", "iam"]],
        "severity": "CRITICAL",
        "impact": "SSRF to cloud metadata endpoint exposes IAM credentials for cloud infrastructure takeover.",
    },
    {
        "name": "Account Takeover via Auth Chain",
        "required_types": [["auth_bypass", "password_reset", "jwt"], ["privilege_escalation", "admin"]],
        "severity": "CRITICAL",
        "impact": "Authentication weakness chained with privilege escalation enables full account takeover.",
    },
    {
        "name": "OAuth Token Theft via Redirect",
        "required_types": [["open_redirect"], ["oauth", "token_theft"]],
        "severity": "HIGH",
        "impact": "Open redirect in OAuth flow allows authorization code/token theft.",
    },
    {
        "name": "Admin Takeover via Mass Assignment",
        "required_types": [["mass_assignment"], ["admin", "privilege"]],
        "severity": "CRITICAL",
        "impact": "Mass assignment on user creation/update enables self-escalation to admin role.",
    },
    {
        "name": "RCE via File Upload",
        "required_types": [["file_upload", "unrestricted_upload"], ["rce", "code_execution", "webshell"]],
        "severity": "CRITICAL",
        "impact": "File upload bypass enables web shell upload and remote code execution.",
    },
    {
        "name": "Persistent XSS Worm",
        "required_types": [["xss_stored", "stored_xss"], ["csrf", "cross_site"]],
        "severity": "HIGH",
        "impact": "Stored XSS combined with CSRF creates self-propagating attack affecting all users.",
    },
    {
        "name": "Financial Fraud via Race Condition",
        "required_types": [["race_condition"], ["payment", "financial", "balance", "transfer"]],
        "severity": "HIGH",
        "impact": "Race condition in financial transaction enables double-spend or fund manipulation.",
    },
]


class ExploitChainAssembler:
    """Detects and persists exploit chains from run findings."""

    def detect_chains(self, findings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Analyze findings to detect exploit chains.

        Args:
            findings: List of finding dicts with at least 'id', 'title', 'type', 'severity'

        Returns:
            List of detected chains, each with title, severity, steps, impact
        """
        if len(findings) < 2:
            return []

        detected: List[Dict[str, Any]] = []

        for pattern in CHAIN_PATTERNS:
            chain_steps = self._match_pattern(pattern, findings)
            if chain_steps and len(chain_steps) >= 2:
                detected.append({
                    "title": pattern["name"],
                    "severity": pattern["severity"],
                    "chain_steps": chain_steps,
                    "total_impact": pattern["impact"],
                })

        logger.info("Detected %d exploit chains from %d findings", len(detected), len(findings))
        return detected

    def _match_pattern(
        self, pattern: Dict[str, Any], findings: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Try to match a chain pattern against available findings."""
        matched_steps: List[Dict[str, Any]] = []

        for type_group in pattern["required_types"]:
            best_match = None
            for finding in findings:
                finding_type = (finding.get("type") or finding.get("finding_type") or "").lower()
                finding_title = (finding.get("title") or "").lower()

                for required_type in type_group:
                    if required_type in finding_type or required_type in finding_title:
                        if not best_match or self._severity_rank(finding) > self._severity_rank(best_match):
                            best_match = finding
                        break

            if best_match:
                step_role = "entry_point" if len(matched_steps) == 0 else "escalation"
                if matched_steps and len(matched_steps) == len(pattern["required_types"]) - 1:
                    step_role = "impact"
                matched_steps.append({
                    "finding_id": str(best_match.get("id", "")),
                    "title": best_match.get("title", "Unknown"),
                    "type": best_match.get("type") or best_match.get("finding_type", "unknown"),
                    "role": step_role,
                })

        # Only return if ALL steps matched
        if len(matched_steps) == len(pattern["required_types"]):
            return matched_steps
        return []

    def _severity_rank(self, finding: Dict[str, Any]) -> int:
        """Convert severity string to numeric rank for comparison."""
        severity = (finding.get("severity") or "INFO").upper()
        return {"CRITICAL": 5, "HIGH": 4, "MEDIUM": 3, "LOW": 2, "INFO": 1}.get(severity, 0)

    def persist_chains(
        self,
        db: Session,
        run_id: str,
        chains: List[Dict[str, Any]],
        tenant_id: Optional[str] = None,
    ) -> int:
        """
        Persist detected chains to the exploit_chains table via raw SQL.

        Returns number of chains persisted.
        """
        persisted = 0
        for chain in chains:
            try:
                import json
                db.execute(
                    sa_text("""
                        INSERT INTO exploit_chains (run_id, tenant_id, title, severity, chain_steps, total_impact)
                        VALUES (:run_id, :tenant_id, :title, :severity, CAST(:steps AS jsonb), :impact)
                        ON CONFLICT DO NOTHING
                    """),
                    {
                        "run_id": run_id,
                        "tenant_id": tenant_id,
                        "title": chain["title"],
                        "severity": chain["severity"],
                        "steps": json.dumps(chain["chain_steps"]),
                        "impact": chain.get("total_impact"),
                    },
                )
                persisted += 1
            except Exception as e:
                logger.warning("Failed to persist chain '%s': %s", chain["title"], e)

        if persisted:
            try:
                db.commit()
            except Exception:
                db.rollback()
            logger.info("Persisted %d exploit chains for run %s", persisted, run_id)

        return persisted
