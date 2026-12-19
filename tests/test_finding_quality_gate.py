import sys
from pathlib import Path

# Ensure securityflash_agents package root is on path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apps.unified_agent.finding_quality_gate import (
    BUG_BOUNTY_STRICT,
    CTF_EXPLOIT,
    evaluate_finding_for_persistence,
)


def test_strict_attack_requires_proof_channel():
    finding = {
        "title": "SQL injection possible in login",
        "finding_type": "sqli",
        "affected_target": "https://target.local/login",
        "evidence_text": "Potential behavior observed during login testing.",
        "pipeline_stage": "ATTACK",
    }
    gate = evaluate_finding_for_persistence(finding, profile=BUG_BOUNTY_STRICT, pipeline_stage="ATTACK")
    assert gate.accepted is False
    assert gate.reason_code == "MISSING_PROOF_CHANNEL"


def test_strict_attack_accepts_http_response_proof():
    finding = {
        "title": "SQL injection extracted user table",
        "finding_type": "sqli",
        "affected_target": "https://target.local/login",
        "evidence_text": "Returned SQL error and dumped rows.",
        "http_response_proof": "You have an error in your SQL syntax near 'OR 1=1' ... users: admin,jane,bob",
        "pipeline_stage": "ATTACK",
    }
    gate = evaluate_finding_for_persistence(finding, profile=BUG_BOUNTY_STRICT, pipeline_stage="ATTACK")
    assert gate.accepted is True
    assert gate.reason_code == "PASS"


def test_strict_blind_injection_accepts_timing_delta():
    finding = {
        "title": "Blind SQLi timing bypass extracted data",
        "finding_type": "sqli",
        "affected_target": "https://target.local/api/user?id=1",
        "evidence_text": "Repeated timing differential observed.",
        "exploit_evidence": {"timing": {"delta_ms": 3500}},
        "pipeline_stage": "ATTACK",
    }
    gate = evaluate_finding_for_persistence(finding, profile=BUG_BOUNTY_STRICT, pipeline_stage="ATTACK")
    assert gate.accepted is True


def test_recon_findings_are_observation_only():
    finding = {
        "title": "Discovered admin endpoint",
        "finding_type": "recon_endpoint",
        "affected_target": "https://target.local/admin",
        "pipeline_stage": "RECON",
    }
    gate = evaluate_finding_for_persistence(finding, profile=BUG_BOUNTY_STRICT, pipeline_stage="RECON")
    assert gate.accepted is False
    assert gate.reason_code == "RECON_OBSERVATION_ONLY"


def test_ctf_profile_still_rejects_thin_signals_without_proof():
    finding = {
        "title": "Potential flag path",
        "finding_type": "path_traversal",
        "affected_target": "https://ctf.local/download",
        "evidence_text": "maybe vuln",
        "pipeline_stage": "ATTACK",
    }
    gate = evaluate_finding_for_persistence(finding, profile=CTF_EXPLOIT, pipeline_stage="ATTACK")
    assert gate.accepted is False
    assert gate.reason_code == "CTF_THIN_SIGNAL"
