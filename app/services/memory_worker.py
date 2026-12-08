"""
Memory Worker - Background processing for session summarization and long-term fact extraction.
Uses LLM prompts to generate summaries and extract user facts with contradiction resolution.
"""

import asyncio
import inspect
import json
import time
from typing import Any, Dict, List, Optional

from app.core.logging import get_logger
from app.services.db_service import SQLiteService
from app.services.llm_service import LLMService

logger = get_logger()


# --- Prompts ---

SESSION_SUMMARY_PROMPT = """
You are an expert conversational summarizer. Analyze the following conversation session and extract a concise summary.
Return valid JSON with keys:
- "topics": list of main topics discussed
- "decisions": key decisions or conclusions reached
- "unresolved": any open questions or pending tasks
- "mood": observed user mood/tone
- "summary_text": a 2-3 sentence narrative overview of the session.
"""

FACT_EXTRACTION_PROMPT = """
You are a memory consolidation expert. Analyze the conversation history and existing long-term memories for user.
Extract durable user facts (name, job, family, preferences, goals, dislikes).
For each extracted fact:
1. Check if it contradicts any existing memory. If it supersedes an old fact, mark it for update.
2. Categorize into: personal, preference, goal, or dislike.
3. Provide confidence score (0.0 to 1.0).
Return valid JSON list of objects.
"""


class MemoryWorker:
    """
    Background worker that generates session summaries and extracts long-term user facts
    without blocking the voice pipeline.
    """

    def __init__(self, llm: LLMService, db: SQLiteService):
        self.llm = llm
        self.db = db

    @staticmethod
    def _build_llm_kwargs(
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, str]:
        kwargs: Dict[str, str] = {}
        if base_url is not None:
            kwargs["base_url"] = base_url
        if api_key is not None:
            kwargs["api_key"] = api_key
        if model is not None:
            kwargs["model"] = model
        return kwargs

    async def summarize_session(
        self,
        messages: List[Dict[str, str]],
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate a session summary using the LLM."""
        conversation = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
        summary_prompt = SESSION_SUMMARY_PROMPT + f"\n\nContext:\n{conversation}"
        llm_kwargs = self._build_llm_kwargs(base_url=base_url, api_key=api_key, model=model)
        try:
            response = self.llm.generate_stream(
                messages=[{"role": "user", "content": summary_prompt}],
                **llm_kwargs,
            )
            if inspect.isawaitable(response):
                response = await response
            raw = "".join([t async for t in response])
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                logger.warning("Could not parse summary JSON; using fallback")
                return {
                    "topics": [],
                    "decisions": [],
                    "unresolved": [],
                    "mood": "neutral",
                    "summary_text": raw[:500],
                }
        except Exception as e:
            logger.error(f"Summarization failed: {e}")
            return {
                "topics": [],
                "decisions": [],
                "unresolved": [],
                "mood": "error",
                "summary_text": f"Failed: {str(e)}",
            }

    async def extract_facts(
        self,
        messages: List[Dict[str, str]],
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Extract long-term user facts from conversation history."""
        conversation = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
        fact_prompt = FACT_EXTRACTION_PROMPT + f"\n\nContext:\n{conversation}"
        llm_kwargs = self._build_llm_kwargs(base_url=base_url, api_key=api_key, model=model)
        try:
            response = self.llm.generate_stream(
                messages=[{"role": "user", "content": fact_prompt}],
                **llm_kwargs,
            )
            if inspect.isawaitable(response):
                response = await response
            raw = "".join([t async for t in response])
            try:
                facts = json.loads(raw)
                if not isinstance(facts, list):
                    return []
                return facts
            except json.JSONDecodeError:
                logger.warning("Could not parse facts JSON; returning empty")
                return []
        except Exception as e:
            logger.error(f"Fact extraction failed: {e}")
            return []

    async def run_memory_tasks(
        self,
        session_id: str,
        user_id: str,
        messages: List[Dict[str, str]],
        extract_facts: bool = True,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        """Run background memory extraction tasks after a session or turn."""
        logger.info(f"Starting background memory tasks for session {session_id}")

        # Generate session summary
        summary = await self.summarize_session(
            messages, base_url=base_url, api_key=api_key, model=model
        )
        try:
            await self.db.add_session_summary(
                session_id=session_id,
                user_id=user_id,
                topics=json.dumps(summary.get("topics", [])),
                decisions=json.dumps(summary.get("decisions", [])),
                unresolved=json.dumps(summary.get("unresolved", [])),
                mood=summary.get("mood"),
                summary_text=summary.get("summary_text", ""),
            )
        except Exception as e:
            logger.error(f"Failed to persist session summary: {e}")

        # Extract user facts (skipped when remember_details=False)
        if extract_facts:
            facts = await self.extract_facts(
                messages, base_url=base_url, api_key=api_key, model=model
            )
            for fact in facts:
                try:
                    fact_text = fact.get("fact_text", "")
                    category = fact.get("category", "personal")
                    confidence = fact.get("confidence", 0.5)

                    # Check for contradictions with existing facts
                    existing_facts = await self.db.get_user_facts(user_id)
                    similar = self._find_contradicting_fact(fact_text, existing_facts)

                    if similar:
                        # Update existing fact instead of duplicating
                        await self.db.update_fact(similar["id"], fact_text, confidence)
                        logger.info(f"Updated existing fact {similar['id']} due to contradiction")
                    else:
                        await self.db.add_fact(
                            user_id=user_id,
                            fact_text=fact_text,
                            category=category,
                            confidence=confidence,
                            source_session_id=session_id,
                        )
                except Exception as e:
                    logger.error(f"Failed to persist fact {fact}: {e}")

        logger.info(f"Memory tasks completed for session {session_id}")

    @staticmethod
    def _find_contradicting_fact(
        new_fact: str,
        existing_facts: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Simple contradiction detection: check for shared significant words."""
        new_words = set(new_fact.lower().split())
        for fact in existing_facts:
            existing_words = set(fact.get("fact_text", "").lower().split())
            if len(new_words & existing_words) >= 2:
                return fact
        return None


async def handle_session_end(
    worker: MemoryWorker,
    session_id: str,
    user_id: str,
    messages: List[Dict[str, str]],
    extract_facts: bool = True,
) -> None:
    """Run memory consolidation as a background task when a session ends."""
    async def _run_with_logging():
        try:
            await worker.run_memory_tasks(
                session_id, user_id, messages, extract_facts=extract_facts
            )
        except Exception as e:
            logger.error(f"Memory task failed for session {session_id}: {e}")
    asyncio.create_task(_run_with_logging())
