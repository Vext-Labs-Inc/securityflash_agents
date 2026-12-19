"""
Validation Checklists — Per-vuln-class checklist definitions.

From the Codex deep research report:
  "A validator should not be a free-form reviewer. It should be a
   checklist-based adjudicator with schema-constrained output."

Each vuln class defines:
  - required_artifacts: Evidence items that MUST be present
  - required_behavioral_proof: Observable behaviors that MUST be demonstrated
  - disqualifiers: Patterns that AUTOMATICALLY reject the finding

Validator output is mechanically usable for gating — not free-form text.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ChecklistResult:
    """Result of evaluating a finding against its vuln-class checklist."""
    score: float  # 0.0-1.0 (fraction of required items present)
    missing_requirements: List[str] = field(default_factory=list)
    disqualified: bool = False
    disqualifier_reason: str = ""

    @property
    def passed(self) -> bool:
        return self.score >= 0.7 and not self.disqualified


@dataclass
class ValidatorVerdict:
    """Schema-constrained validator output — NOT free-form text."""
    decision: str  # "validated", "candidate", "needs_manual", "rejected"
    missing_requirements: List[str] = field(default_factory=list)
    exploit_chain_depth: int = 0
    evidence_refs: List[str] = field(default_factory=list)
    checklist_score: float = 0.0
    rationale: str = ""  # Short, evidence-citing (internal only)
    has_independent_evidence: bool = False
    reproduction_method: Optional[str] = None  # "browser_replay", "http_replay", "oob_callback"


VALIDATION_CHECKLISTS: Dict[str, Dict[str, List[str]]] = {
    "injection_exec": {
        "required_artifacts": [
            "baseline_request_response",
            "exploit_request_response",
            "timing_measurements_or_data",
        ],
        "required_behavioral_proof": [
            "data_extraction_or_command_output",
            "differential_from_baseline",
        ],
        "disqualifiers": [
            "evidence_only_shows_error_message",
            "single_timing_measurement",
            "payload_reflected_but_not_executed",
        ],
    },
    "xss": {
        "required_artifacts": [
            "baseline_page_dom",
            "exploit_page_dom",
            "payload_used",
        ],
        "required_behavioral_proof": [
            "js_execution_confirmed",
            "payload_renders_in_dom_not_source",
        ],
        "disqualifiers": [
            "reflection_in_source_only",
            "payload_in_html_comment",
            "csp_blocks_execution",
            "self_xss_only",
        ],
    },
    "auth_access": {
        "required_artifacts": [
            "victim_authenticated_request",
            "attacker_request_to_same_resource",
            "response_comparison",
        ],
        "required_behavioral_proof": [
            "different_user_data_accessed",
        ],
        "disqualifiers": [
            "only_public_data_accessed",
            "same_user_different_session",
            "parameter_guessing_without_access",
        ],
    },
    "ssrf": {
        "required_artifacts": [
            "exploit_request_with_internal_url",
            "oob_callback_evidence_or_response",
        ],
        "required_behavioral_proof": [
            "internal_service_response_or_callback",
            "different_from_normal_response",
        ],
        "disqualifiers": [
            "only_dns_lookup_no_http",
            "response_identical_to_baseline",
        ],
    },
    "file_ops": {
        "required_artifacts": [
            "exploit_request_with_traversal_path",
            "response_with_file_contents",
        ],
        "required_behavioral_proof": [
            "known_file_content_in_response",
        ],
        "disqualifiers": [
            "path_in_error_message_only",
            "upload_accepted_but_not_accessible",
        ],
    },
    "business_logic": {
        "required_artifacts": [
            "normal_workflow_trace",
            "exploited_workflow_trace",
            "three_reproductions",
        ],
        "required_behavioral_proof": [
            "financial_or_privilege_impact",
            "reproducible_three_plus_times",
        ],
        "disqualifiers": [
            "single_occurrence",
            "no_measurable_impact",
        ],
    },
    "client_side": {
        "required_artifacts": [
            "exploit_request_with_payload",
            "response_headers_showing_redirect",
        ],
        "required_behavioral_proof": [
            "redirect_to_external_domain_or_state_change",
        ],
        "disqualifiers": [
            "url_in_html_body_not_redirect",
            "redirect_to_same_domain",
            "csrf_token_present_and_validated",
        ],
    },
    "deserial_crypto": {
        "required_artifacts": [
            "serialized_payload",
            "deserialization_response",
        ],
        "required_behavioral_proof": [
            "code_execution_or_object_creation",
        ],
        "disqualifiers": [
            "deserialization_error_only",
            "theoretical_gadget_chain",
        ],
    },
    "infra_config": {
        "required_artifacts": [
            "misconfiguration_evidence",
            "exploit_leveraging_misconfiguration",
        ],
        "required_behavioral_proof": [
            "data_exfiltration_or_admin_access_via_misconfig",
        ],
        "disqualifiers": [
            "missing_header_without_exploit_chain",
            "cors_without_credentials_flag",
            "version_disclosure_only",
        ],
    },
    "supply_chain": {
        "required_artifacts": [
            "vulnerable_dependency_identified",
            "exploit_poc_for_specific_cve",
        ],
        "required_behavioral_proof": [
            "cve_exploit_working_on_target",
        ],
        "disqualifiers": [
            "outdated_version_without_exploit",
            "cve_not_applicable_to_deployment",
        ],
    },
    "secrets": {
        "required_artifacts": [
            "credential_or_key_in_response",
            "authentication_attempt_with_credential",
        ],
        "required_behavioral_proof": [
            "credential_authenticates_successfully",
            "access_to_protected_resource",
        ],
        "disqualifiers": [
            "example_or_placeholder_credential",
            "credential_rotated_or_expired",
            "public_api_key_without_sensitive_scope",
        ],
    },
    "cache_http": {
        "required_artifacts": [
            "poisoned_request",
            "victim_request_showing_poisoned_response",
        ],
        "required_behavioral_proof": [
            "different_user_receives_poisoned_content",
        ],
        "disqualifiers": [
            "cache_only_stores_for_same_user",
            "no_evidence_of_victim_impact",
        ],
    },
    "cloud": {
        "required_artifacts": [
            "cloud_resource_access_evidence",
            "data_listing_or_download",
        ],
        "required_behavioral_proof": [
            "sensitive_data_in_bucket_or_metadata",
        ],
        "disqualifiers": [
            "empty_bucket_listed",
            "public_static_assets_only",
        ],
    },
    "subdomain_dns": {
        "required_artifacts": [
            "dangling_dns_record",
            "takeover_proof_page",
        ],
        "required_behavioral_proof": [
            "content_served_on_victim_subdomain",
        ],
        "disqualifiers": [
            "dns_record_pointed_at_active_service",
        ],
    },
    "api_security": {
        "required_artifacts": [
            "api_request_response_pair",
            "schema_or_introspection_result",
        ],
        "required_behavioral_proof": [
            "unauthorized_data_access_or_mutation",
        ],
        "disqualifiers": [
            "introspection_enabled_without_sensitive_data",
            "rate_limit_slowed_but_not_bypassed",
        ],
    },
    "cms": {
        "required_artifacts": [
            "cms_version_fingerprint",
            "cve_matching_evidence",
            "exploit_request_response",
        ],
        "required_behavioral_proof": [
            "cve_exploit_successful_on_target",
        ],
        "disqualifiers": [
            "version_detected_but_patched",
            "plugin_installed_but_not_activated",
        ],
    },
    "websocket": {
        "required_artifacts": [
            "websocket_handshake_capture",
            "cross_origin_connection_proof",
        ],
        "required_behavioral_proof": [
            "unauthorized_message_accepted",
        ],
        "disqualifiers": [
            "same_origin_only",
        ],
    },
    "waf_bypass": {
        "required_artifacts": [
            "blocked_payload_evidence",
            "bypass_payload_evidence",
            "underlying_vuln_exploitation",
        ],
        "required_behavioral_proof": [
            "underlying_vulnerability_exploited",
        ],
        "disqualifiers": [
            "bypass_without_underlying_vuln",
            "waf_bypass_only",
        ],
    },
    "zero_day": {
        "required_artifacts": [
            "baseline_request_response",
            "anomaly_request_response",
            "hypothesis_statement",
            "three_reproduction_attempts",
            "two_different_payload_confirmations",
        ],
        "required_behavioral_proof": [
            "behavioral_delta_from_baseline",
            "security_relevant_impact",
        ],
        "disqualifiers": [
            "single_reproduction_only",
            "no_explicit_hypothesis",
            "informational_anomaly_without_impact",
        ],
    },
    "rce_chain": {
        "required_artifacts": [
            "entry_point_chain_evidence",
            "two_different_command_outputs",
        ],
        "required_behavioral_proof": [
            "arbitrary_command_execution",
            "output_captured_or_oob_confirmed",
        ],
        "disqualifiers": [
            "single_command_output_only",
            "theoretical_rce_without_execution",
        ],
    },
    "tls_ssl": {
        "required_artifacts": [
            "handshake_capture",
            "mitm_or_downgrade_evidence",
        ],
        "required_behavioral_proof": [
            "session_data_intercepted",
        ],
        "disqualifiers": [
            "weak_cipher_supported_but_not_exploited",
            "tls_1_0_supported_without_mitm",
        ],
    },
}


def evaluate_checklist(
    chain_group: str,
    finding_evidence: Dict[str, Any],
    chain_steps: Optional[List[Dict]] = None,
) -> ChecklistResult:
    """
    Evaluate a finding against its vuln-class checklist.
    Returns a ChecklistResult with score, missing items, and disqualification status.
    """
    checklist = VALIDATION_CHECKLISTS.get(chain_group)
    if not checklist:
        # Unknown group — apply zero_day checklist (most conservative)
        checklist = VALIDATION_CHECKLISTS.get("zero_day", {})
        if not checklist:
            return ChecklistResult(score=0.0, missing_requirements=["unknown_chain_group"])

    required_artifacts = checklist.get("required_artifacts", [])
    required_proof = checklist.get("required_behavioral_proof", [])
    disqualifiers = checklist.get("disqualifiers", [])

    # Collect all evidence keys from finding and chain steps
    evidence_keys = set()
    if finding_evidence:
        evidence_keys.update(finding_evidence.keys())
        # Also check nested evidence values for artifact names
        for v in finding_evidence.values():
            if isinstance(v, str) and v.strip():
                evidence_keys.add(v.strip().lower().replace(" ", "_"))
    if chain_steps:
        for step in chain_steps:
            step_evidence = step.get("evidence", {})
            if isinstance(step_evidence, dict):
                evidence_keys.update(step_evidence.keys())

    # Check for disqualifiers
    for disq in disqualifiers:
        if disq in evidence_keys:
            return ChecklistResult(
                score=0.0,
                disqualified=True,
                disqualifier_reason=disq,
            )

    # Check required artifacts and proof
    all_required = required_artifacts + required_proof
    missing = []
    for req in all_required:
        if req not in evidence_keys:
            missing.append(req)

    total = len(all_required) if all_required else 1
    present = total - len(missing)
    score = present / total

    return ChecklistResult(
        score=score,
        missing_requirements=missing,
    )
