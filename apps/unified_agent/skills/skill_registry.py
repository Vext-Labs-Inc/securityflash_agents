"""
Skill Registry - Discover, install, and manage skills.

Like MoltBot's ClawHub, this registry allows:
- Discovery of available skills
- Installation from remote sources
- Version management
- Activation/deactivation
"""

import os
import json
import logging
import httpx
from pathlib import Path
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime

from .skill_loader import Skill, SkillLoader, BUILTIN_SKILLS, SKILLS_DIR

logger = logging.getLogger(__name__)

# Remote skill registry URL (like ClawHub)
SKILL_REGISTRY_URL = os.getenv("VEXT_SKILL_REGISTRY_URL", "https://skills.vext.security")


@dataclass
class RemoteSkill:
    """A skill available in the remote registry."""

    name: str
    description: str
    version: str
    author: str
    download_url: str
    downloads: int = 0
    rating: float = 0.0
    tags: List[str] = field(default_factory=list)
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class SkillRegistry:
    """Registry for managing skills."""

    def __init__(self, skills_dir: Optional[str] = None):
        self.skills_dir = Path(skills_dir or SKILLS_DIR)
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self.loader = SkillLoader(self.skills_dir)

        # Cache of loaded skills
        self._skills: Dict[str, Skill] = {}
        self._loaded = False

        # State file for tracking installed skills
        self._state_file = self.skills_dir / ".registry_state.json"
        self._state = self._load_state()

    def _load_state(self) -> Dict[str, Any]:
        """Load registry state from disk."""
        if self._state_file.exists():
            try:
                return json.loads(self._state_file.read_text())
            except:
                pass
        return {"installed": {}, "disabled": []}

    def _save_state(self):
        """Save registry state to disk."""
        self._state_file.write_text(json.dumps(self._state, indent=2))

    def load_skills(self, include_builtin: bool = True) -> List[Skill]:
        """Load all available skills."""
        if self._loaded:
            return list(self._skills.values())

        # Load builtin skills
        if include_builtin:
            for skill in BUILTIN_SKILLS:
                if skill.name not in self._state.get("disabled", []):
                    self._skills[skill.name] = skill
                    logger.debug(f"Loaded builtin skill: {skill.name}")

        # Load installed skills
        for skill in self.loader.load_all_skills():
            if skill.name not in self._state.get("disabled", []):
                self._skills[skill.name] = skill
                logger.debug(f"Loaded installed skill: {skill.name}")

        self._loaded = True
        logger.info(f"Loaded {len(self._skills)} skills total")
        return list(self._skills.values())

    def get_skill(self, name: str) -> Optional[Skill]:
        """Get a specific skill by name."""
        if not self._loaded:
            self.load_skills()
        return self._skills.get(name)

    def get_skills_for_context(self, context: str) -> List[Skill]:
        """Get skills that should activate for given context."""
        if not self._loaded:
            self.load_skills()

        active_skills = []
        context_lower = context.lower()

        for skill in self._skills.values():
            if not skill.enabled:
                continue

            # Check if any trigger matches
            for trigger in skill.triggers:
                if trigger.lower() in context_lower:
                    active_skills.append(skill)
                    break

            # Check auto-activate
            if skill.auto_activate and skill not in active_skills:
                active_skills.append(skill)

        return active_skills

    def build_skill_prompt(self, context: str) -> str:
        """Build a prompt from relevant skills for the given context."""
        skills = self.get_skills_for_context(context)

        if not skills:
            return ""

        prompt_parts = ["# Active Skills\n"]
        for skill in skills:
            prompt_parts.append(skill.to_prompt())

        return "\n".join(prompt_parts)

    async def search_remote(self, query: str) -> List[RemoteSkill]:
        """Search for skills in the remote registry."""
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(
                    f"{SKILL_REGISTRY_URL}/api/skills/search",
                    params={"q": query},
                    timeout=10.0
                )
                if response.status_code == 200:
                    data = response.json()
                    return [RemoteSkill(**s) for s in data.get("skills", [])]
        except Exception as e:
            logger.warning(f"Failed to search remote registry: {e}")

        return []

    async def install_skill(self, skill_name: str, source: Optional[str] = None) -> bool:
        """Install a skill from the remote registry or URL."""
        try:
            # Determine download URL
            if source:
                download_url = source
            else:
                # Search registry for skill
                results = await self.search_remote(skill_name)
                if not results:
                    logger.error(f"Skill {skill_name} not found in registry")
                    return False
                download_url = results[0].download_url

            # Download skill
            async with httpx.AsyncClient() as client:
                response = await client.get(download_url, timeout=30.0)
                if response.status_code != 200:
                    logger.error(f"Failed to download skill: {response.status_code}")
                    return False

                content = response.text

            # Save to skills directory
            skill_dir = self.skills_dir / skill_name.replace(" ", "_").lower()
            skill_dir.mkdir(exist_ok=True)
            (skill_dir / "SKILL.md").write_text(content)

            # Update state
            self._state["installed"][skill_name] = {
                "source": download_url,
                "installed_at": datetime.utcnow().isoformat(),
            }
            self._save_state()

            # Reload skills
            self._loaded = False
            self.load_skills()

            logger.info(f"Installed skill: {skill_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to install skill {skill_name}: {e}")
            return False

    def uninstall_skill(self, skill_name: str) -> bool:
        """Uninstall a skill."""
        skill_dir = self.skills_dir / skill_name.replace(" ", "_").lower()

        if not skill_dir.exists():
            logger.warning(f"Skill {skill_name} not installed")
            return False

        try:
            import shutil
            shutil.rmtree(skill_dir)

            # Update state
            if skill_name in self._state["installed"]:
                del self._state["installed"][skill_name]
            self._save_state()

            # Reload skills
            self._loaded = False
            self.load_skills()

            logger.info(f"Uninstalled skill: {skill_name}")
            return True

        except Exception as e:
            logger.error(f"Failed to uninstall skill {skill_name}: {e}")
            return False

    def disable_skill(self, skill_name: str):
        """Disable a skill without uninstalling."""
        if skill_name not in self._state["disabled"]:
            self._state["disabled"].append(skill_name)
            self._save_state()

        if skill_name in self._skills:
            del self._skills[skill_name]

        logger.info(f"Disabled skill: {skill_name}")

    def enable_skill(self, skill_name: str):
        """Re-enable a disabled skill."""
        if skill_name in self._state["disabled"]:
            self._state["disabled"].remove(skill_name)
            self._save_state()

        # Reload to pick up the skill
        self._loaded = False
        self.load_skills()

        logger.info(f"Enabled skill: {skill_name}")

    def list_installed(self) -> List[str]:
        """List all installed skill names."""
        return list(self._state.get("installed", {}).keys())

    def list_disabled(self) -> List[str]:
        """List all disabled skill names."""
        return self._state.get("disabled", [])
