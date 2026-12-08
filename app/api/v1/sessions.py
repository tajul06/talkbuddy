"""
TalkBuddy — Session CRUD endpoints.
"""

from typing import Any, List, Optional

from fastapi import APIRouter, HTTPException, Query

from app.core.config import settings
from app.core.logging import get_logger
from app.schemas.chat import (
    PastSessionMessage,
    PastSessionResponse,
    SessionCreateRequest,
    SessionHistoryResponse,
    SessionResponse,
)
from app.services.db_service import SQLiteService
from app.services.session_service import session_service

logger = get_logger()
router = APIRouter()

# Global DB service (injected from main.py)
db_service: Optional[SQLiteService] = None


def init_services(db: SQLiteService) -> None:
    """Called by main.py to inject the SQLite database service."""
    global db_service
    db_service = db


def _normalize_topics(raw_topics: Any) -> dict:
    """Ensure topics deserialized from JSON conform to a dict schema."""
    if isinstance(raw_topics, dict):
        return raw_topics
    if isinstance(raw_topics, list) and raw_topics:
        return {"topics": raw_topics}
    return {}


@router.post("/sessions", response_model=SessionResponse, summary="Create a new session")
async def create_session(request: SessionCreateRequest) -> SessionResponse:
    """
    Create a new conversation session.
    Optionally provide a custom session ID and system prompt.
    """
    user_id = request.user_id or "default_user"
    session = session_service.create(
        session_id=request.session_id,
        system_prompt=request.system_prompt,
        user_id=user_id,
    )

    # Sync user to DB
    if session_service.db:
        await session_service.db.ensure_user(user_id)

    return SessionResponse(
        session_id=session.session_id,
        created_at=session.created_at,
        last_activity=session.last_activity,
        message_count=len(session.history),
        system_prompt=session.system_prompt,
        user_id=user_id,
    )


@router.get("/sessions", response_model=List[str], summary="List all active sessions")
async def list_sessions() -> List[str]:
    """
    Get a list of all active session IDs.
    Expired sessions are automatically cleaned up.
    """
    return session_service.list_sessions()


@router.get("/sessions/history", response_model=List[PastSessionResponse], summary="List past sessions")
async def list_session_history(
    user_id: str = Query(default="default_user", description="User ID"),
    limit: int = Query(default=50, ge=1, le=200, description="Max past sessions to return"),
) -> List[PastSessionResponse]:
    """
    List persisted past sessions for a user, including summaries and transcripts.
    """
    if not db_service or not db_service.is_connected:
        raise HTTPException(status_code=503, detail="Database service unavailable")

    past_sessions = await db_service.list_past_sessions(user_id, limit)
    results: List[PastSessionResponse] = []
    for s in past_sessions:
        transcript_data = await db_service.get_session_transcript(s["session_id"])
        raw_messages = transcript_data.get("messages", []) if transcript_data else []
        results.append(
            PastSessionResponse(
                session_id=s["session_id"],
                persona_id=s.get("persona_id"),
                persona_name=s.get("persona_name"),
                created_at=s["created_at"],
                ended_at=s.get("ended_at"),
                duration_seconds=s.get("duration_seconds", 0.0),
                summary_text=s.get("summary_text"),
                topics=_normalize_topics(s.get("topics")),
                transcript=[
                    PastSessionMessage(
                        role=m["role"],
                        content=m["content"],
                        timestamp=m["timestamp"],
                    )
                    for m in raw_messages
                ],
            )
        )
    return results


@router.delete("/sessions/history", summary="Clear past session history")
async def clear_session_history(
    user_id: str = Query(default="default_user", description="User ID"),
) -> dict:
    """
    Clear all persisted past sessions, messages, and summaries for a user.
    """
    if not db_service or not db_service.is_connected:
        raise HTTPException(status_code=503, detail="Database service unavailable")

    await db_service.clear_user_history(user_id)
    return {"status": "cleared", "user_id": user_id}


@router.get("/sessions/{session_id}", response_model=SessionHistoryResponse, summary="Get session details")
async def get_session(session_id: str) -> SessionHistoryResponse:
    """
    Get full conversation history for a session.
    Falls back to persisted SQLite transcript when not in active memory.
    """
    session = session_service.get(session_id)
    if session is not None:
        return SessionHistoryResponse(
            session_id=session.session_id,
            created_at=session.created_at,
            last_activity=session.last_activity,
            system_prompt=session.system_prompt,
            user_id=session.user_id,
            history=[{"role": m.role, "content": m.content} for m in session.history],
        )

    if db_service and db_service.is_connected:
        transcript = await db_service.get_session_transcript(session_id)
        if transcript is not None:
            messages = transcript.get("messages", [])
            system_prompt = next(
                (m["content"] for m in messages if m["role"] == "system"),
                settings.llm.system_prompt,
            )
            return SessionHistoryResponse(
                session_id=transcript["session_id"],
                created_at=transcript["created_at"],
                last_activity=transcript["last_activity"],
                system_prompt=system_prompt,
                user_id=transcript.get("user_id", "default_user"),
                history=[{"role": m["role"], "content": m["content"]} for m in messages],
            )

    raise HTTPException(status_code=404, detail=f"Session {session_id} not found")


@router.delete("/sessions/{session_id}", summary="Delete a session")
async def delete_session(session_id: str) -> dict:
    """
    Delete a conversation session and its persisted history.
    """
    deleted = session_service.delete(session_id, summarize=False)
    db_deleted = False
    if db_service and db_service.is_connected:
        db_deleted = await db_service.delete_session_record(session_id)

    if not deleted and not db_deleted:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")

    return {"session_id": session_id, "status": "deleted"}
