"""
Finding Validator

Uses LLM to validate security findings for training data quality.
Classifies findings as true positive, false positive, or needs manual review.
Assigns CVSS scores and confidence levels.
"""
import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of validating a finding."""
    finding_id: str
    is_true_positive: bool
    confidence: float  # 0.0 - 1.0
    cvss_vector: Optional[str]
    cvss_score: Optional[float]
    corrected_severity: Optional[str]
    validation_notes: str
    needs_manual_review: bool
    validated_at: datetime


VALIDATION_SCHEMA = {
    "type": "object",
    "properties": {
        "classification": {
            "type": "string",
            "enum": ["TRUE_POSITIVE", "FALSE_POSITIVE", "NEEDS_MANUAL_REVIEW"],
            "description": "Whether this is a real vulnerability"
        },
        "confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": "Confidence in the classification (0.0-1.0)"
        },
        "cvss_v3_1_vector": {
            "type": "string",
            "description": "CVSS v3.1 vector string (e.g., CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H)"
        },
        "cvss_v3_1_score": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 10.0,
            "description": "CVSS v3.1 base score"
        },
        "corrected_severity": {
            "type": "string",
            "enum": ["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"],
            "description": "Corrected severity based on CVSS score"
        },
        "reasoning": {
            "type": "string",
            "description": "Detailed explanation of the classification decision"
        },
        "missing_evidence": {
            "type": "array",
            "items": {"type": "string"},
            "description": "What additional evidence would strengthen this finding"
        }
    },
    "required": ["classification", "confidence", "reasoning"]
}


class FindingValidator:
    """
    Validates security findings using LLM.

    Used to create high-quality training data for fine-tuning.
    """

    VALIDATION_PROMPT = """You are an expert security researcher validating vulnerability findings.

Analyze this finding and determine if it is a TRUE_POSITIVE (real vulnerability),
FALSE_POSITIVE (not a real vulnerability), or NEEDS_MANUAL_REVIEW (uncertain).

## Finding Details

**Title:** {title}
**Reported Severity:** {severity}
**Category:** {category}
**Finding Type:** {finding_type}
**Affected Target:** {affected_target}

**Description:**
{description}

**Reproducibility Steps:**
{reproducibility}

**Evidence:**
{evidence}

## Your Task

1. Analyze if this is a real, exploitable vulnerability
2. Consider if the evidence conclusively proves the vulnerability
3. Assign an accurate CVSS v3.1 score based on impact
4. Note any missing evidence that would strengthen the finding

Be rigorous - only classify as TRUE_POSITIVE if evidence clearly demonstrates:
- The vulnerability exists
- It can be exploited
- There is real security impact

Respond with JSON matching the schema provided."""

    def __init__(self, llm_provider):
        """
        Initialize validator with an LLM provider.

        Args:
            llm_provider: Any LLM provider implementing chat_json()
        """
        self.llm = llm_provider

    async def validate_finding(
        self,
        finding: Dict[str, Any],
        evidence: List[Dict[str, Any]]
    ) -> ValidationResult:
        """
        Validate a single finding.

        Args:
            finding: Finding dict with title, severity, description, etc.
            evidence: List of evidence items (screenshots, logs, responses)

        Returns:
            ValidationResult with classification and scores
        """
        # Format evidence for prompt
        evidence_text = self._format_evidence(evidence)

        # Build prompt
        prompt = self.VALIDATION_PROMPT.format(
            title=finding.get("title", "Unknown"),
            severity=finding.get("severity", "Unknown"),
            category=finding.get("category", "Unknown"),
            finding_type=finding.get("finding_type", "Unknown"),
            affected_target=finding.get("affected_target", "Unknown"),
            description=finding.get("description_md", "No description"),
            reproducibility=finding.get("reproducibility_md", "No steps provided"),
            evidence=evidence_text
        )

        try:
            # Call LLM for validation
            response = self.llm.chat_json(
                system_prompt=prompt,
                messages=[{"role": "user", "content": "Validate this finding."}],
                json_schema=VALIDATION_SCHEMA,
                temperature=0.1  # Low temperature for consistency
            )

            # Parse result
            classification = response.get("classification", "NEEDS_MANUAL_REVIEW")
            is_true_positive = classification == "TRUE_POSITIVE"
            needs_manual = classification == "NEEDS_MANUAL_REVIEW"

            return ValidationResult(
                finding_id=finding.get("id", "unknown"),
                is_true_positive=is_true_positive,
                confidence=response.get("confidence", 0.5),
                cvss_vector=response.get("cvss_v3_1_vector"),
                cvss_score=response.get("cvss_v3_1_score"),
                corrected_severity=response.get("corrected_severity"),
                validation_notes=response.get("reasoning", ""),
                needs_manual_review=needs_manual,
                validated_at=datetime.utcnow()
            )

        except Exception as e:
            logger.error("Validation failed for finding %s: %s", finding.get("id"), e)
            return ValidationResult(
                finding_id=finding.get("id", "unknown"),
                is_true_positive=False,
                confidence=0.0,
                cvss_vector=None,
                cvss_score=None,
                corrected_severity=None,
                validation_notes=f"Validation error: {str(e)}",
                needs_manual_review=True,
                validated_at=datetime.utcnow()
            )

    async def validate_batch(
        self,
        findings: List[Dict[str, Any]],
        get_evidence_fn,
        batch_size: int = 5,
        on_progress=None
    ) -> List[ValidationResult]:
        """
        Validate multiple findings in batches.

        Args:
            findings: List of finding dicts
            get_evidence_fn: Async function to fetch evidence for a finding
            batch_size: Number of concurrent validations
            on_progress: Optional callback(completed, total)

        Returns:
            List of ValidationResults
        """
        results = []
        total = len(findings)

        for i in range(0, total, batch_size):
            batch = findings[i:i + batch_size]

            # Validate batch concurrently
            batch_results = await asyncio.gather(*[
                self._validate_with_evidence(f, get_evidence_fn)
                for f in batch
            ])

            results.extend(batch_results)

            if on_progress:
                on_progress(len(results), total)

            logger.info("Validated %d/%d findings", len(results), total)

        return results

    async def _validate_with_evidence(
        self,
        finding: Dict[str, Any],
        get_evidence_fn
    ) -> ValidationResult:
        """Fetch evidence and validate a finding."""
        try:
            evidence = await get_evidence_fn(finding.get("evidence_ids", []))
            return await self.validate_finding(finding, evidence)
        except Exception as e:
            logger.error("Failed to validate finding %s: %s", finding.get("id"), e)
            return ValidationResult(
                finding_id=finding.get("id", "unknown"),
                is_true_positive=False,
                confidence=0.0,
                cvss_vector=None,
                cvss_score=None,
                corrected_severity=None,
                validation_notes=f"Error: {str(e)}",
                needs_manual_review=True,
                validated_at=datetime.utcnow()
            )

    def _format_evidence(self, evidence: List[Dict[str, Any]]) -> str:
        """Format evidence items for the prompt."""
        if not evidence:
            return "No evidence provided."

        parts = []
        for i, e in enumerate(evidence, 1):
            e_type = e.get("evidence_type", "unknown")
            metadata = e.get("evidence_metadata", {})

            if e_type == "command_output":
                tool = metadata.get("tool_used", "unknown tool")
                stdout = metadata.get("stdout", "")[:2000]  # Truncate long output
                returncode = metadata.get("returncode", "unknown")
                parts.append(f"[Evidence {i}] Command output from {tool}:\n```\n{stdout}\n```\nReturn code: {returncode}")

            elif e_type == "request_response":
                request = metadata.get("request", {})
                response = metadata.get("response", {})
                parts.append(
                    f"[Evidence {i}] HTTP Request/Response:\n"
                    f"Request: {request.get('method', 'GET')} {request.get('url', 'unknown')}\n"
                    f"Response Status: {response.get('status_code', 'unknown')}\n"
                    f"Response Body (truncated): {str(response.get('body', ''))[:1000]}"
                )

            elif e_type == "screenshot":
                parts.append(f"[Evidence {i}] Screenshot: {e.get('artifact_uri', 'no URI')}")

            elif e_type == "llm_response":
                content = metadata.get("content", "")[:1000]
                parts.append(f"[Evidence {i}] LLM Analysis:\n{content}")

            else:
                parts.append(f"[Evidence {i}] {e_type}: {json.dumps(metadata)[:500]}")

        return "\n\n".join(parts)


def export_training_data(results: List[ValidationResult], findings: List[Dict]) -> List[Dict]:
    """
    Export validated findings as training data.

    Args:
        results: Validation results from FindingValidator
        findings: Original finding dicts

    Returns:
        List of training examples in instruction-tuning format
    """
    training_data = []

    # Build lookup
    finding_map = {f["id"]: f for f in findings}

    for result in results:
        if result.needs_manual_review:
            continue  # Skip uncertain classifications

        finding = finding_map.get(result.finding_id)
        if not finding:
            continue

        training_data.append({
            "instruction": "Analyze this security finding and determine if it is a true positive vulnerability.",
            "input": json.dumps({
                "title": finding.get("title"),
                "severity": finding.get("severity"),
                "category": finding.get("category"),
                "description": finding.get("description_md"),
                "affected_target": finding.get("affected_target")
            }),
            "output": json.dumps({
                "classification": "TRUE_POSITIVE" if result.is_true_positive else "FALSE_POSITIVE",
                "confidence": result.confidence,
                "cvss_score": result.cvss_score,
                "reasoning": result.validation_notes
            }),
            "metadata": {
                "finding_id": result.finding_id,
                "validated_at": result.validated_at.isoformat(),
                "confidence": result.confidence
            }
        })

    return training_data
