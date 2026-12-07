"""
TalkBuddy — Session and conversation history manager with memory persistence.
Coordinates short-term memory (recent turns) with persistent long-term memory
via SQL database and memory service.
"""

import asyncio
import time
import uuid
from typing import Any, Callable, Coroutine, Dict, List, Optional

from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.constants import SESSION_MAX_HISTORY, SESSION_TTL_SECONDS
from app.core.logging import get_logger
from app.pipeline.interruption import InterruptionCoordinator
from app.services.db_service import SQLiteService
from app.services.memory_service import MemoryService
from app.services.memory_worker import MemoryWorker, handle_session_end

logger = get_logger()


def _schedule_task(coro: Coroutine[Any, Any, Any]) -> None:
    """Schedule a coroutine on the running event loop, or close it if no loop is running."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        coro.close()
        return
    loop.create_task(coro)


class ChatMessage(BaseModel):
    """A single chat message in conversation history."""
    role: str  # "system" | "user" | "assistant"
    content: str
    timestamp: float = Field(default_factory=time.time)


class SessionState:
    """
    Holds all state for a single conversation session.
    Includes conversation history, memory coordinator, and interruption coordinator.
    """

    def __init__(
        self,
        session_id: str,
        system_prompt: Optional[str] = None,
        user_id: str = "default_user",
    ):
        self.session_id = session_id
        self.user_id = user_id
        self.created_at = time.time()
        self.last_activity = time.time()
        self.system_prompt = system_prompt or settings.llm.system_prompt
        self.history: List[ChatMessage] = [
            ChatMessage(role="system", content=self.system_prompt)
        ]
        self.coordinator = InterruptionCoordinator()
        self.is_speaking = False

    def add_message(self, role: str, content: str) -> None:
        """Add a message to conversation history and update activity timestamp."""
        self.history.append(ChatMessage(role=role, content=content))
        self.last_activity = time.time()

        # Prune old messages if exceeding max history (preserve system prompt at index 0)
        if len(self.history) > SESSION_MAX_HISTORY:
            self.history = [self.history[0]] + self.history[-(SESSION_MAX_HISTORY - 1):]

    async def get_context(
        self,
        memory_service: Optional[MemoryService] = None,
        include_long_term_facts: bool = True,
    ) -> List[Dict[str, str]]:
        """
        Get enriched conversation context for LLM.

        If memory_service is provided, assembles:
        [System prompt] → [Long-term facts] → [Session summaries] → [Recent turns]

        Returns raw history dicts if memory_service is None (backward compatible).
        """
        if memory_service is None:
            return [{"role": m.role, "content": m.content} for m in self.history]

        system_prompt = (
            self.history[0].content
            if self.history and self.history[0].role == "system"
            else self.system_prompt
        )

        # Get recent turns (excluding system prompt, which is passed explicitly)
        recent_turns = [
            {"role": m.role, "content": m.content}
            for m in self.history[1:]  # Skip the system message
        ]

        return await memory_service.assemble_prompt(
            session_id=self.session_id,
            user_id=self.user_id,
            recent_turns=recent_turns,
            new_message=None,
            include_long_term_facts=include_long_term_facts,
            system_prompt=system_prompt,
        )

    def is_expired(self) -> bool:
        """Check if session has exceeded TTL idle timeout."""
        return time.time() - self.last_activity > SESSION_TTL_SECONDS

    def get_all_messages(self) -> List[Dict[str, str]]:
        """Get all messages (for persistence)."""
        return [{"role": m.role, "content": m.content, "timestamp": m.timestamp} for m in self.history]


class SessionService:
    """
    Manages all conversation sessions with database persistence.
    Provides CRUD operations, automatic TTL cleanup, and memory integration.
    """

    def __init__(
        self,
        db: Optional[SQLiteService] = None,
        memory_service: Optional[MemoryService] = None,
        memory_worker: Optional[MemoryWorker] = None,
        ttl_seconds: int = SESSION_TTL_SECONDS,
    ):
        self._sessions: Dict[str, SessionState] = {}
        self.ttl_seconds = ttl_seconds
        self.db = db
        self.memory_service = memory_service
        self.memory_worker = memory_worker

    def create(
        self,
        session_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
        user_id: str = "default_user",
        persist: bool = True,
    ) -> SessionState:
        """
        Create a new session.

        Args:
            session_id: Optional custom session ID (auto-generated if None)
            system_prompt: Optional custom system prompt
            user_id: User identifier for memory persistence
            persist: Whether to schedule creation in the database

        Returns:
            The newly created SessionState
        """
        self._cleanup_expired()

        session_id = session_id or str(uuid.uuid4())
        session = SessionState(session_id, system_prompt, user_id)
        self._sessions[session_id] = session

        # Create session in database
        if persist and self.db:
            _schedule_task(self.db.create_session(session_id, user_id))

        logger.debug(f"Created session {session_id} for user {user_id}")
        return session

    def get_or_create(
        self,
        session_id: Optional[str] = None,
        system_prompt: Optional[str] = None,
        user_id: str = "default_user",
        persist: bool = True,
    ) -> SessionState:
        """
        Get an existing session or create a new one if not found.
        """
        self._cleanup_expired()

        if session_id and session_id in self._sessions:
            return self._sessions[session_id]

        return self.create(session_id, system_prompt, user_id, persist=persist)

    def get(self, session_id: str) -> Optional[SessionState]:
        """
        Get a session by ID without creating.
        """
        self._cleanup_expired()
        return self._sessions.get(session_id)

    def delete(self, session_id: str, summarize: bool = True) -> bool:
        """
        Delete a session by ID and optionally trigger memory consolidation.
        """
        session = self._sessions.get(session_id)
        if session:
            # Trigger background memory processing
            if summarize and self.memory_worker and self.db:
                history_dicts = [
                    {"role": m.role, "content": m.content}
                    for m in session.history[1:]
                ]
                _schedule_task(
                    handle_session_end(
                        self.memory_worker,
                        session_id,
                        session.user_id,
                        history_dicts,
                    )
                )

            del self._sessions[session_id]
            logger.debug(f"Deleted session {session_id}")
            return True
        return False

    def mark_session_ended(self, session_id: str) -> None:
        """Mark a session as ended in the database."""
        if self.db:
            _schedule_task(self.db.end_session(session_id))

    def count(self) -> int:
        """Get the number of active sessions."""
        return len(self._sessions)

    def _cleanup_expired(self) -> None:
        """Remove sessions that have exceeded the TTL idle timeout."""
        expired = [
            sid for sid, session in self._sessions.items()
            if session.is_expired()
        ]
        for sid in expired:
            # Mark as ended before cleanup
            self.mark_session_ended(sid)
            del self._sessions[sid]
            logger.debug(f"Expired session {sid} removed")

    def list_sessions(self) -> List[str]:
        """List all active session IDs."""
        self._cleanup_expired()
        return list(self._sessions.keys())

    def sync_session_to_db(self, session: SessionState) -> None:
        """Sync session messages to the database."""
        if not self.db:
            return

        async def _sync():
            messages = session.get_all_messages()
            for msg in messages:
                try:
                    await self.db.add_message(
                        session_id=session.session_id,
                        role=msg["role"],
                        content=msg["content"]
                    )
                except Exception as e:
                    logger.error(f"Failed to sync message: {e}")

        _schedule_task(_sync())


# Global session service singleton
session_service = SessionService()
