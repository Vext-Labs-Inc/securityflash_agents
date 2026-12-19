"""
CVE Draft Generator — auto-generates CVE-quality vulnerability writeups.

Takes confirmed findings with novelty classification and produces
structured CVE reports with CVSS scoring, proof-of-concept code,
and remediation guidance.
"""
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from apps.avr.novelty_classifier import NoveltyVerdict

logger = logging.getLogger(__name__)


@dataclass
class CVEDraft:
    """CVE-quality vulnerability writeup."""
    title: str
    description: str              # Structured CVE description
    cvss_vector: str              # CVSS 3.1 vector string
    cvss_score: float
    cwe_id: str                   # Nearest CWE or "NVD-CWE-noinfo"
    affected_product: str
    affected_versions: str
    proof_of_concept: str         # Reproducible PoC (curl/Python)
    remediation: str              # Specific fix recommendation
    references: List[str] = field(default_factory=list)
    novelty_verdict: Optional[NoveltyVerdict] = None
    anomaly_chain: List[str] = field(default_factory=list)  # Anomaly IDs
    status: str = "DRAFT"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "description": self.description,
            "cvss_vector": self.cvss_vector,
            "cvss_score": self.cvss_score,
            "cwe_id": self.cwe_id,
            "affected_product": self.affected_product,
            "affected_versions": self.affected_versions,
            "proof_of_concept": self.proof_of_concept,
            "remediation": self.remediation,
            "references": self.references,
            "novelty_verdict": self.novelty_verdict.to_dict() if self.novelty_verdict else {},
            "anomaly_chain": self.anomaly_chain,
            "status": self.status,
        }


class CVEDraftGenerator:
    """Generates CVE-quality writeups for confirmed novel findings.

    Uses Opus for high-quality generation with the full evidence chain.
    Enforces CVE format compliance via structured output.
    """

    def __init__(self, llm_provider):
        self.llm = llm_provider

    def generate(self, finding: Dict, anomaly_chain: List[Dict],
                 novelty_verdict: NoveltyVerdict) -> CVEDraft:
        """Generate a CVE-quality report from a finding + anomaly evidence chain.

        Args:
            finding: The confirmed finding dict with description, evidence, etc.
            anomaly_chain: List of anomaly dicts that led to this discovery
            novelty_verdict: NoveltyClassifier output

        Returns:
            CVEDraft with all fields populated
        """
        prompt = f"""You are a security researcher writing a CVE-quality vulnerability report.

FINDING:
- Title: {finding.get('title', 'Unknown')}
- Type: {finding.get('finding_type', 'unknown')}
- Severity: {finding.get('severity', 'MEDIUM')}
- Target: {finding.get('affected_target', '')}
- Description: {finding.get('description_md', '')[:1500]}

EXPLOIT EVIDENCE:
{json.dumps(finding.get('exploit_evidence', {}), indent=2)[:2000]}

ANOMALY CHAIN (how this was discovered):
{json.dumps(anomaly_chain[:5], indent=2)[:3000]}

NOVELTY ASSESSMENT:
- Verdict: {novelty_verdict.verdict}
- Nearest CWE: {novelty_verdict.nearest_cwe or 'None'}
- Similarity to known patterns: {novelty_verdict.similarity_score:.2f}
- Suggested class name: {novelty_verdict.suggested_class_name}

Generate a COMPLETE CVE report. Respond as JSON with these fields:

1. "title": Short descriptive title (max 100 chars)
2. "description": CVE-format description following the pattern:
   "[Product] [version] allows [attack type] via [vector] because [root cause]."
3. "cvss_vector": Full CVSS 3.1 vector string (e.g., "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:N")
   Justify each dimension:
   - AV (Attack Vector): N=Network, A=Adjacent, L=Local, P=Physical
   - AC (Attack Complexity): L=Low, H=High
   - PR (Privileges Required): N=None, L=Low, H=High
   - UI (User Interaction): N=None, R=Required
   - S (Scope): U=Unchanged, C=Changed
   - C/I/A (Confidentiality/Integrity/Availability Impact): N=None, L=Low, H=High
4. "cvss_score": Numeric score (0.0-10.0)
5. "cwe_id": Most appropriate CWE ID (e.g., "CWE-89") or "NVD-CWE-noinfo" if truly novel
6. "affected_product": Product name
7. "affected_versions": Version range or "Unknown" if not determinable
8. "proof_of_concept": Minimal reproducible PoC in curl or Python (max 10 lines).
   Must reproduce in <5 steps. Include exact request and expected response.
9. "remediation": Specific code-level fix recommendation with example
10. "references": List of relevant reference URLs (empty if none)

Be precise and technical. The PoC must be actually reproducible."""

        try:
            response = self.llm.generate(prompt, model_override="opus", structured=True)
        except Exception as e:
            logger.error("CVE draft generation failed: %s", e)
            return self._fallback_draft(finding, novelty_verdict)

        return CVEDraft(
            title=response.get("title", finding.get("title", "Unknown Vulnerability")),
            description=response.get("description", finding.get("description_md", "")[:500]),
            cvss_vector=response.get("cvss_vector", ""),
            cvss_score=float(response.get("cvss_score", 0.0)),
            cwe_id=response.get("cwe_id", novelty_verdict.nearest_cwe or "NVD-CWE-noinfo"),
            affected_product=response.get("affected_product", "Unknown"),
            affected_versions=response.get("affected_versions", "Unknown"),
            proof_of_concept=response.get("proof_of_concept", ""),
            remediation=response.get("remediation", ""),
            references=response.get("references", []),
            novelty_verdict=novelty_verdict,
            anomaly_chain=[a.get("id", "") for a in anomaly_chain if isinstance(a, dict)],
        )

    def _fallback_draft(self, finding: Dict, novelty_verdict: NoveltyVerdict) -> CVEDraft:
        """Create a minimal draft when LLM generation fails."""
        return CVEDraft(
            title=finding.get("title", "Unknown Vulnerability"),
            description=finding.get("description_md", "")[:500],
            cvss_vector="",
            cvss_score=0.0,
            cwe_id=novelty_verdict.nearest_cwe or "NVD-CWE-noinfo",
            affected_product="Unknown",
            affected_versions="Unknown",
            proof_of_concept="[Generation failed — manual PoC required]",
            remediation="[Generation failed — manual remediation required]",
            novelty_verdict=novelty_verdict,
            status="DRAFT",
        )
