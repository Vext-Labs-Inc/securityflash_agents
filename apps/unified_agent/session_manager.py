"""
Session Manager - Manage agent sessions with compaction and history.

Features:
- Session compaction (/compact) - reduce token usage by summarizing
- Session history - agent-to-agent coordination
- Multi-agent routing - isolated sessions per workspace
"""

import os
import json
import logging
import hashlib
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Any
from datetime import datetime, timezone
from uuid import uuid4

logger = logging.getLogger(__name__)

# Session storage directory
SESSIONS_DIR = os.getenv("VEXT_SESSIONS_DIR", os.path.expanduser("~/.vext/sessions"))
MAX_MESSAGES_BEFORE_COMPACT = int(os.getenv("VEXT_MAX_MESSAGES_COMPACT", "50"))
COMPACT_SUMMARY_TOKENS = int(os.getenv("VEXT_COMPACT_SUMMARY_TOKENS", "1000"))


@dataclass
class Message:
    """A single message in a session."""
    role: str  # "user", "assistant", "system", "tool"
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Session:
    """An agent session with conversation history."""
    id: str
    agent_id: str
    program_id: str
    created_at: str
    messages: List[Message] = field(default_factory=list)
    summary: Optional[str] = None
    compacted_at: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "agent_id": self.agent_id,
            "program_id": self.program_id,
            "created_at": self.created_at,
            "messages": [asdict(m) for m in self.messages],
            "summary": self.summary,
            "compacted_at": self.compacted_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "Session":
        messages = [Message(**m) for m in data.get("messages", [])]
        return cls(
            id=data["id"],
            agent_id=data["agent_id"],
            program_id=data["program_id"],
            created_at=data["created_at"],
            messages=messages,
            summary=data.get("summary"),
            compacted_at=data.get("compacted_at"),
            metadata=data.get("metadata", {}),
        )


class SessionManager:
    """Manage agent sessions with compaction support."""

    def __init__(self, llm_provider=None, sessions_dir: Optional[str] = None):
        self.sessions_dir = Path(sessions_dir or SESSIONS_DIR)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self.llm = llm_provider

        # Active sessions in memory
        self._sessions: Dict[str, Session] = {}

    def create_session(self, agent_id: str, program_id: str, metadata: Dict = None) -> Session:
        """Create a new session."""
        session = Session(
            id=str(uuid4()),
            agent_id=agent_id,
            program_id=program_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            metadata=metadata or {},
        )

        self._sessions[session.id] = session
        self._save_session(session)

        logger.info(f"Created session {session.id} for agent {agent_id}")
        return session

    def get_session(self, session_id: str) -> Optional[Session]:
        """Get a session by ID."""
        if session_id in self._sessions:
            return self._sessions[session_id]

        # Try loading from disk
        session = self._load_session(session_id)
        if session:
            self._sessions[session_id] = session

        return session

    def add_message(self, session_id: str, role: str, content: str, metadata: Dict = None):
        """Add a message to a session."""
        session = self.get_session(session_id)
        if not session:
            logger.warning(f"Session {session_id} not found")
            return

        message = Message(role=role, content=content, metadata=metadata or {})
        session.messages.append(message)

        # Check if compaction is needed
        if len(session.messages) >= MAX_MESSAGES_BEFORE_COMPACT:
            logger.info(f"Session {session_id} has {len(session.messages)} messages, triggering auto-compact")
            self.compact(session_id)

        self._save_session(session)

    def compact(self, session_id: str) -> bool:
        """
        Compact a session by summarizing older messages.

        This reduces token usage by:
        1. Summarizing all but the last N messages
        2. Replacing old messages with the summary
        3. Keeping recent messages for context
        """
        session = self.get_session(session_id)
        if not session:
            return False

        if len(session.messages) < 10:
            logger.info(f"Session {session_id} too short to compact")
            return False

        # Keep last 10 messages, summarize the rest
        messages_to_summarize = session.messages[:-10]
        messages_to_keep = session.messages[-10:]

        if not messages_to_summarize:
            return True

        # Generate summary
        summary_content = self._generate_summary(messages_to_summarize, session.summary)

        if summary_content:
            # Update session
            session.messages = messages_to_keep
            session.summary = summary_content
            session.compacted_at = datetime.now(timezone.utc).isoformat()

            self._save_session(session)
            logger.info(f"Compacted session {session_id}: {len(messages_to_summarize)} messages summarized")
            return True

        return False

    def _generate_summary(self, messages: List[Message], existing_summary: Optional[str] = None) -> Optional[str]:
        """Generate a summary of messages using LLM."""
        if not self.llm:
            # Fallback to simple text extraction
            return self._simple_summary(messages, existing_summary)

        try:
            # Build context for summarization
            context = ""
            if existing_summary:
                context = f"Previous summary:\n{existing_summary}\n\nNew messages to summarize:\n"

            for msg in messages:
                context += f"{msg.role}: {msg.content[:500]}\n"

            prompt = f"""Summarize this conversation history into a concise summary that captures:
1. Key discoveries and findings
2. Important decisions made
3. Current state and progress
4. Any vulnerabilities or issues found

Keep the summary under {COMPACT_SUMMARY_TOKENS} tokens.

{context}"""

            response = self.llm.chat(
                system_prompt="You are a helpful assistant that summarizes security testing sessions.",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )

            return response.get("content", response) if isinstance(response, dict) else response

        except Exception as e:
            logger.error(f"Failed to generate summary: {e}")
            return self._simple_summary(messages, existing_summary)

    def _simple_summary(self, messages: List[Message], existing_summary: Optional[str] = None) -> str:
        """Simple fallback summary without LLM."""
        summary_parts = []

        if existing_summary:
            summary_parts.append(f"Previous: {existing_summary[:500]}")

        # Extract key info from messages
        findings = []
        actions = []

        for msg in messages:
            content = msg.content.lower()
            if "found" in content or "vulnerability" in content or "xss" in content or "sqli" in content:
                findings.append(msg.content[:200])
            if msg.role == "assistant" and ("executing" in content or "running" in content):
                actions.append(msg.content[:100])

        if findings:
            summary_parts.append(f"Findings: {'; '.join(findings[:5])}")
        if actions:
            summary_parts.append(f"Actions: {'; '.join(actions[:5])}")

        summary_parts.append(f"Total messages compacted: {len(messages)}")

        return " | ".join(summary_parts)

    def get_context_for_agent(self, session_id: str) -> str:
        """Get the full context (summary + recent messages) for an agent."""
        session = self.get_session(session_id)
        if not session:
            return ""

        context_parts = []

        if session.summary:
            context_parts.append(f"## Previous Session Summary\n{session.summary}\n")

        if session.messages:
            context_parts.append("## Recent Conversation")
            for msg in session.messages[-20:]:  # Last 20 messages
                context_parts.append(f"{msg.role}: {msg.content}")

        return "\n".join(context_parts)

    # Session history for multi-agent coordination
    def get_sessions_for_program(self, program_id: str) -> List[Session]:
        """Get all sessions for a program (for agent-to-agent coordination)."""
        sessions = []

        for session_file in self.sessions_dir.glob("*.json"):
            try:
                data = json.loads(session_file.read_text())
                if data.get("program_id") == program_id:
                    sessions.append(Session.from_dict(data))
            except Exception as e:
                logger.debug(f"Failed to load session {session_file}: {e}")

        return sessions

    def get_session_history(self, program_id: str, limit: int = 10) -> List[Dict]:
        """Get summarized history of recent sessions for coordination."""
        sessions = self.get_sessions_for_program(program_id)

        # Sort by created_at descending
        sessions.sort(key=lambda s: s.created_at, reverse=True)

        history = []
        for session in sessions[:limit]:
            history.append({
                "session_id": session.id,
                "agent_id": session.agent_id,
                "created_at": session.created_at,
                "summary": session.summary or "No summary",
                "message_count": len(session.messages),
                "metadata": session.metadata,
            })

        return history

    # Persistence
    def _save_session(self, session: Session):
        """Save session to disk."""
        filepath = self.sessions_dir / f"{session.id}.json"
        filepath.write_text(json.dumps(session.to_dict(), indent=2))

    def _load_session(self, session_id: str) -> Optional[Session]:
        """Load session from disk."""
        filepath = self.sessions_dir / f"{session_id}.json"
        if not filepath.exists():
            return None

        try:
            data = json.loads(filepath.read_text())
            return Session.from_dict(data)
        except Exception as e:
            logger.error(f"Failed to load session {session_id}: {e}")
            return None

    def delete_session(self, session_id: str):
        """Delete a session."""
        if session_id in self._sessions:
            del self._sessions[session_id]

        filepath = self.sessions_dir / f"{session_id}.json"
        if filepath.exists():
            filepath.unlink()

        logger.info(f"Deleted session {session_id}")
