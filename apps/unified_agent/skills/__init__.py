"""
VEXT Skills System - Dynamic capability loading like MoltBot/OpenClaw.

Skills are packaged instructions that can be dynamically loaded to extend agent capabilities.
Each skill is a SKILL.md file with structured instructions and tool definitions.
"""

from .skill_loader import SkillLoader, Skill
from .skill_registry import SkillRegistry

__all__ = ["SkillLoader", "Skill", "SkillRegistry"]
