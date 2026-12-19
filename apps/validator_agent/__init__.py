"""
Validator Agent - Verifies findings from attack agents.

Responsibilities:
- Reproduce vulnerabilities
- Verify not false positives
- Assess impact and severity
- Generate proof-of-concept
- Calculate CVSS score
- Prepare for human review
"""
from .validator import ValidatorAgent

__all__ = ["ValidatorAgent"]
