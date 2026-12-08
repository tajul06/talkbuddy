"""
Memory Service - Prompt assembly and memory management for TalkBuddy.
Combines system prompt, long-term facts, session summaries, and conversation history
into a single enriched prompt for the LLM.
"""

import time
from typing import Any, Dict, List, Optional

from app.core.config import LLMSettings
from app.core.logging import get_logger
from app.services.db_service import SQLiteService

logger = get_logger()


class MemoryService:
    """
    Coordinates prompt assembly using short-term (recent turns), session summaries,
    and long-term memories (facts). Maintains context order:
    [System + Persona] → [Long-term Facts] → [Session Summaries] → [Recent Turns] → [New Message]
    """

    def __init__(
        self,
        db: SQLiteService,
        default_system_prompt: str,
        default_user_id: str = "default_user",
    ):
        self.db = db
        self.default_system_prompt = default_system_prompt
        self.default_user_id = default_user_id

    async def assemble_prompt(
        self,
        session_id: str,
        user_id: str,
        recent_turns: List[Dict[str, str]],
        new_message: Optional[Dict[str, str]] = None,
        include_long_term_facts: bool = True,
        system_prompt: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """
        Assemble full prompt according to the required memory layers.

        Returns a list of message dicts ready for LLM consumption.
        """
        messages = []

        # 1. System prompt + persona (always included)
        messages.append({
            "role": "system",
            "content": system_prompt if system_prompt is not None else self.default_system_prompt,
        })

        # 2. User long-term facts (skipped when remember_details=False)
        if include_long_term_facts:
            facts = await self._get_user_facts(user_id)
            if facts:
                facts_section = "\n\n### Known Facts About The User:\n"
                facts_section += "\n".join(
                    f"- {fact.get('fact_text', '')}" for fact in facts
                )
                messages.append({"role": "system", "content": facts_section})

        # 3. Recent session summaries (last 3 summaries)
        summaries = await self._get_recent_summaries(user_id)
        if summaries:
            summaries_section = "\n\n### Previous Conversation Summaries:\n"
            for summary in summaries:
                timestamp_str = self._format_timestamp(summary.get("created_at"))
                summary_line = f"- [Session {timestamp_str}]: {summary.get('summary_text', '')}"
                summaries_section += summary_line + "\n"
            messages.append({"role": "system", "content": summaries_section})

        # 4. Recent conversation turns (last 10-20 from the current session)
        if recent_turns:
            start_idx = max(0, len(recent_turns) - 20)
            for turn in recent_turns[start_idx:]:
                messages.append({
                    "role": turn.get("role", "user"),
                    "content": turn.get("content", ""),
                })

        # 5. New message (if provided)
        if new_message:
            messages.append({
                "role": new_message.get("role", "user"),
                "content": new_message.get("content", ""),
            })

        return messages

    async def _get_user_facts(
        self,
        user_id: str,
        category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch user long-term facts from SQLite."""
        try:
            return await self.db.get_user_facts(user_id, category) or []
        except Exception as e:
            logger.error(f"Failed to get user facts for {user_id}: {e}")
            return []

    async def _get_recent_summaries(self, user_id: str, limit: int = 3) -> List[Dict[str, Any]]:
        """Fetch recent session summaries for a user."""
        try:
            return await self.db.get_recent_summaries(user_id, limit) or []
        except Exception as e:
            logger.error(f"Failed to get summaries for {user_id}: {e}")
            return []

    def _format_timestamp(self, timestamp: Any) -> str:
        """Convert numeric or string timestamp to human-readable format."""
        try:
            ts = float(timestamp)
            return time.strftime("%Y-%m-%d", time.localtime(ts))
        except Exception:
            return str(timestamp)[:10]

    def set_user_id(self, user_id: str) -> None:
        """Update the user ID for future memory operations."""
        self.default_user_id = user_id


# Utility helper for creating a MemoryService from settings
async def create_memory_service(db: SQLiteService, settings: LLMSettings) -> MemoryService:
    """Factory to initialize a MemoryService with default system prompt."""
    return MemoryService(
        db=db,
        default_system_prompt=settings.system_prompt,
        default_user_id="default_user",
    )