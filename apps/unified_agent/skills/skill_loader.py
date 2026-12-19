"""
Skill Loader - Load and parse SKILL.md files.

Skills are markdown files with structured sections:
- Name and description
- Required tools
- Activation triggers
- Instructions for the agent
"""

import os
import re
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any

logger = logging.getLogger(__name__)

# Default skills directory
SKILLS_DIR = os.getenv("VEXT_SKILLS_DIR", os.path.expanduser("~/.vext/skills"))


@dataclass
class Skill:
    """A loaded skill with parsed metadata and instructions."""

    name: str
    description: str
    version: str = "1.0.0"
    author: str = "unknown"

    # Activation
    triggers: List[str] = field(default_factory=list)  # Keywords that activate this skill
    auto_activate: bool = False  # Auto-activate when relevant

    # Requirements
    required_tools: List[str] = field(default_factory=list)  # e.g., ["browser", "nuclei"]
    required_env: List[str] = field(default_factory=list)  # Required env vars

    # Instructions
    system_prompt: str = ""  # Additional system prompt for this skill
    instructions: str = ""  # Main skill instructions
    examples: List[Dict[str, str]] = field(default_factory=list)  # Example conversations

    # Metadata
    source_path: Optional[str] = None
    enabled: bool = True

    def to_prompt(self) -> str:
        """Convert skill to agent-consumable prompt."""
        prompt_parts = [f"## Skill: {self.name}", f"{self.description}", ""]

        if self.instructions:
            prompt_parts.append("### Instructions")
            prompt_parts.append(self.instructions)
            prompt_parts.append("")

        if self.examples:
            prompt_parts.append("### Examples")
            for ex in self.examples:
                prompt_parts.append(f"User: {ex.get('user', '')}")
                prompt_parts.append(f"Agent: {ex.get('agent', '')}")
                prompt_parts.append("")

        return "\n".join(prompt_parts)


class SkillLoader:
    """Load skills from SKILL.md files."""

    def __init__(self, skills_dir: Optional[str] = None):
        self.skills_dir = Path(skills_dir or SKILLS_DIR)
        self.skills_dir.mkdir(parents=True, exist_ok=True)

    def load_skill(self, skill_path: Path) -> Optional[Skill]:
        """Load a single skill from a SKILL.md file."""
        if not skill_path.exists():
            logger.warning(f"Skill file not found: {skill_path}")
            return None

        try:
            content = skill_path.read_text()
            return self._parse_skill(content, str(skill_path))
        except Exception as e:
            logger.error(f"Failed to load skill {skill_path}: {e}")
            return None

    def load_all_skills(self) -> List[Skill]:
        """Load all skills from the skills directory."""
        skills = []

        if not self.skills_dir.exists():
            logger.info(f"Skills directory does not exist: {self.skills_dir}")
            return skills

        for skill_dir in self.skills_dir.iterdir():
            if skill_dir.is_dir():
                skill_file = skill_dir / "SKILL.md"
                if skill_file.exists():
                    skill = self.load_skill(skill_file)
                    if skill:
                        skills.append(skill)

        logger.info(f"Loaded {len(skills)} skills from {self.skills_dir}")
        return skills

    def _parse_skill(self, content: str, source_path: str) -> Skill:
        """Parse SKILL.md content into a Skill object."""

        # Extract frontmatter (YAML between --- markers)
        frontmatter = {}
        main_content = content

        fm_match = re.match(r'^---\s*\n(.*?)\n---\s*\n', content, re.DOTALL)
        if fm_match:
            import yaml
            try:
                frontmatter = yaml.safe_load(fm_match.group(1)) or {}
            except:
                pass
            main_content = content[fm_match.end():]

        # Extract sections from markdown
        sections = self._extract_sections(main_content)

        # Build skill from parsed data
        skill = Skill(
            name=frontmatter.get("name", sections.get("title", "Unnamed Skill")),
            description=frontmatter.get("description", sections.get("description", "")),
            version=frontmatter.get("version", "1.0.0"),
            author=frontmatter.get("author", "unknown"),
            triggers=frontmatter.get("triggers", []),
            auto_activate=frontmatter.get("auto_activate", False),
            required_tools=frontmatter.get("required_tools", []),
            required_env=frontmatter.get("required_env", []),
            system_prompt=sections.get("system_prompt", ""),
            instructions=sections.get("instructions", main_content),
            examples=self._parse_examples(sections.get("examples", "")),
            source_path=source_path,
            enabled=frontmatter.get("enabled", True),
        )

        return skill

    def _extract_sections(self, content: str) -> Dict[str, str]:
        """Extract markdown sections by headers."""
        sections = {}
        current_section = "main"
        current_content = []

        for line in content.split("\n"):
            header_match = re.match(r'^#+\s+(.+)$', line)
            if header_match:
                # Save previous section
                sections[current_section] = "\n".join(current_content).strip()
                # Start new section
                current_section = header_match.group(1).lower().replace(" ", "_")
                current_content = []
            else:
                current_content.append(line)

        # Save last section
        sections[current_section] = "\n".join(current_content).strip()

        return sections

    def _parse_examples(self, examples_content: str) -> List[Dict[str, str]]:
        """Parse example conversations from markdown."""
        examples = []

        # Split by User: markers
        parts = re.split(r'User:\s*', examples_content)
        for part in parts[1:]:  # Skip first empty part
            lines = part.strip().split("\n")
            user_lines = []
            agent_lines = []
            in_agent = False

            for line in lines:
                if line.startswith("Agent:"):
                    in_agent = True
                    agent_lines.append(line[6:].strip())
                elif in_agent:
                    agent_lines.append(line)
                else:
                    user_lines.append(line)

            if user_lines or agent_lines:
                examples.append({
                    "user": "\n".join(user_lines).strip(),
                    "agent": "\n".join(agent_lines).strip(),
                })

        return examples


# Built-in skills
BUILTIN_SKILLS = [
    Skill(
        name="XSS Hunter",
        description="Find Cross-Site Scripting vulnerabilities using browser automation",
        triggers=["xss", "cross-site scripting", "script injection"],
        auto_activate=True,
        required_tools=["browser"],
        instructions="""
When hunting for XSS vulnerabilities:
1. Identify all input fields (forms, URL params, headers)
2. Map reflection context and encoding (HTML, attribute, JS)
3. Capture baseline request/response artifacts
4. Look for DOM-based sinks and sources in JavaScript
5. Document evidence and conditions for safe validation
6. Avoid payload strings or exploit steps
7. Report findings with artifact references only
""",
    ),
    Skill(
        name="SQL Injection Finder",
        description="Discover SQL injection vulnerabilities",
        triggers=["sqli", "sql injection", "database"],
        auto_activate=True,
        required_tools=["sqlmap", "browser"],
        instructions="""
When hunting for SQL injection:
1. Identify parameters that might interact with database
2. Capture baseline responses and error signals
3. Look for consistent server-side error patterns
4. Use allowlisted tools in safe mode only when signals justify
5. Record artifacts for deterministic validation
6. Avoid payload strings or exploit steps
7. Test all input vectors safely: GET, POST, cookies, headers
""",
    ),
    Skill(
        name="IDOR Detector",
        description="Find Insecure Direct Object Reference vulnerabilities",
        triggers=["idor", "access control", "authorization"],
        auto_activate=True,
        required_tools=["browser"],
        instructions="""
When hunting for IDOR:
1. Identify endpoints with object IDs (user_id, order_id, etc.)
2. Use known in-scope identifiers from authorized responses
3. Map authorization checks and error behaviors
4. Capture request/response artifacts
5. Check API endpoints for authorization signals
6. Document potential access control gaps
7. Avoid brute force or credential guessing
""",
    ),
    Skill(
        name="Reconnaissance",
        description="Gather information about the target",
        triggers=["recon", "reconnaissance", "discovery", "enumerate"],
        auto_activate=True,
        required_tools=["amass", "httpx", "waybackurls", "gau"],
        instructions="""
During reconnaissance:
1. Enumerate subdomains with amass
2. Check for live hosts with httpx
3. Gather historical URLs with waybackurls and gau
4. Identify technology stack
5. Map application structure
6. Find hidden endpoints and parameters
7. Look for exposed sensitive files
""",
    ),
]
