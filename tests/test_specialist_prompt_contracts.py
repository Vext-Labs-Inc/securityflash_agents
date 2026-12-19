import sys
from pathlib import Path

# Ensure securityflash_agents package root is on path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apps.unified_agent.specializations import _ALL_SPECIALTIES


def test_attack_specialists_include_universal_evidence_contract():
    for spec in _ALL_SPECIALTIES:
        if spec.pipeline_stage != "ATTACK":
            continue
        assert "UNIVERSAL ATTACK EVIDENCE CONTRACT" in spec.system_prompt
        assert "EXACT payload + EXACT URL + EXACT server response" in spec.system_prompt


def test_recon_specialists_explicitly_disallow_vulnerability_reporting():
    for spec in _ALL_SPECIALTIES:
        if spec.pipeline_stage != "RECON":
            continue
        assert "RECON REPORTING POLICY" in spec.system_prompt
        assert "Do NOT report vulnerabilities" in spec.system_prompt
