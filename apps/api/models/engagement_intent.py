"""Canonical engagement intent enums shared by orchestrator/runtime code."""

from enum import Enum


class EngagementIntent(str, Enum):
    CTF_FLAG = "CTF_FLAG"
    BUG_BOUNTY = "BUG_BOUNTY"
    CLIENT_COMPLIANCE = "CLIENT_COMPLIANCE"


class IntentSource(str, Enum):
    EXPLICIT = "explicit"
    SCOPE_DEFAULT = "scope_default"
    LEGACY_MAPPED = "legacy_mapped"
    CLASSIFIER = "classifier"
    HEURISTIC = "heuristic"
    DEFAULT = "default"

