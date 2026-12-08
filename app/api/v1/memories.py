"""
TalkBuddy — Memory Management REST API endpoints.

Provides CRUD operations for long-term user facts and session summaries.
"""

from typing import Any, List, Optional

from fastapi import APIRouter, HTTPException, Query

from app.core.logging import get_logger
from app.schemas.chat import (
    MemoryFactCreate,
    MemoryFactResponse,
    MemoryFactUpdate,
    MemorySummaryResponse,
)
from app.services.db_service import SQLiteService

logger = get_logger()
router = APIRouter()

# Global DB service (injected from main.py)
db_service: Optional[SQLiteService] = None


def init_services(db: SQLiteService, memory_service=None) -> None:
    """Called by main.py to inject service instance."""
    global db_service
    db_service = db


@router.get("/memory/facts", response_model=List[MemoryFactResponse], summary="List user facts")
async def list_facts(
    user_id: str = Query(default="default_user", description="User ID"),
    category: Optional[str] = Query(default=None, description="Filter by category"),
) -> List[MemoryFactResponse]:
    """
    List all long-term memory facts for a user.
    Optional filter by category: personal, preference, goal, dislike.
    """
    if not db_service or not db_service.is_connected:
        raise HTTPException(status_code=503, detail="Memory service unavailable")

    try:
        facts = await db_service.get_user_facts(user_id, category)
        return [
            MemoryFactResponse(
                id=f["id"],
                user_id=user_id,
                fact_text=f["fact_text"],
                category=f["category"],
                confidence=f["confidence"],
                source_session_id=f.get("source_session_id"),
                created_at=f["created_at"],
                updated_at=f["updated_at"],
            )
            for f in facts
        ]
    except Exception as e:
        logger.error(f"Failed to list facts: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve facts")


@router.post("/memory/facts", response_model=MemoryFactResponse, summary="Create a fact")
async def create_fact(request: MemoryFactCreate) -> MemoryFactResponse:
    """
    Create a new long-term memory fact for a user.
    """
    if not db_service or not db_service.is_connected:
        raise HTTPException(status_code=503, detail="Memory service unavailable")

    try:
        fact_id = await db_service.add_fact(
            user_id=request.user_id,
            fact_text=request.fact_text,
            category=request.category,
            confidence=request.confidence,
            source_session_id=request.source_session_id,
        )

        if fact_id is None:
            raise HTTPException(status_code=500, detail="Failed to create fact")

        facts = await db_service.get_user_facts(request.user_id)
        created = next((f for f in facts if f["id"] == fact_id), None)

        return MemoryFactResponse(
            id=fact_id,
            user_id=request.user_id,
            fact_text=request.fact_text,
            category=request.category,
            confidence=request.confidence,
            source_session_id=request.source_session_id,
            created_at=created["created_at"] if created else 0.0,
            updated_at=created["updated_at"] if created else 0.0,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to create fact: {e}")
        raise HTTPException(status_code=500, detail="Failed to create fact")


@router.put("/memory/facts/{fact_id}", response_model=MemoryFactResponse, summary="Update a fact")
async def update_fact(
    fact_id: int,
    request: MemoryFactUpdate,
    user_id: str = Query(default="default_user", description="User ID"),
) -> MemoryFactResponse:
    """
    Update an existing long-term memory fact.
    Only the fields present in the request body are written; omit a field to leave it unchanged.
    """
    if not db_service or not db_service.is_connected:
        raise HTTPException(status_code=503, detail="Memory service unavailable")

    # Fetch current state so we don't wipe unset fields
    try:
        facts = await db_service.get_user_facts(user_id)
        current = next((f for f in facts if f["id"] == fact_id), None)
        if current is None:
            raise HTTPException(status_code=404, detail=f"Fact {fact_id} not found")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to fetch fact {fact_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch fact")

    merged_text = request.fact_text if request.fact_text is not None else current["fact_text"]
    merged_conf = request.confidence if request.confidence is not None else current["confidence"]

    try:
        await db_service.update_fact(fact_id, merged_text, merged_conf)
        updated_facts = await db_service.get_user_facts(user_id)
        updated = next((f for f in updated_facts if f["id"] == fact_id), current)
        return MemoryFactResponse(
            id=fact_id,
            user_id=updated["user_id"],
            fact_text=merged_text,
            category=updated["category"],
            confidence=merged_conf,
            source_session_id=updated.get("source_session_id"),
            created_at=updated["created_at"],
            updated_at=updated["updated_at"],
        )
    except Exception as e:
        logger.error(f"Failed to update fact {fact_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to update fact")


@router.delete("/memory/facts/{fact_id}", summary="Delete a fact")
async def delete_fact(fact_id: int) -> dict:
    """
    Delete a specific long-term memory fact.
    """
    if not db_service or not db_service.is_connected:
        raise HTTPException(status_code=503, detail="Memory service unavailable")

    try:
        await db_service.delete_fact(fact_id)
        return {"status": "deleted", "fact_id": fact_id}
    except Exception as e:
        logger.error(f"Failed to delete fact {fact_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to delete fact")


@router.delete("/memory/facts", summary="Wipe all user facts")
async def delete_all_facts(
    user_id: str = Query(default="default_user", description="User ID"),
) -> dict:
    """
    Delete ALL long-term memory facts for a user.
    """
    if not db_service or not db_service.is_connected:
        raise HTTPException(status_code=503, detail="Memory service unavailable")

    try:
        await db_service.delete_all_user_facts(user_id)
        return {"status": "wiped", "user_id": user_id}
    except Exception as e:
        logger.error(f"Failed to wipe facts for user {user_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to wipe facts")


def _normalize_json_dict(val: Any) -> dict:
    """Normalize JSON fields (which MemoryWorker may store as lists) into dicts."""
    if isinstance(val, dict):
        return val
    if isinstance(val, list):
        return {"items": val} if val else {}
    return {}


@router.get("/memory/summaries", response_model=List[MemorySummaryResponse], summary="List session summaries")
async def list_summaries(
    user_id: str = Query(default="default_user", description="User ID"),
    limit: int = Query(default=10, ge=1, le=50, description="Max summaries to return"),
) -> List[MemorySummaryResponse]:
    """
    List past session summaries for a user.
    """
    if not db_service or not db_service.is_connected:
        raise HTTPException(status_code=503, detail="Memory service unavailable")

    try:
        summaries = await db_service.get_recent_summaries(user_id, limit)
        return [
            MemorySummaryResponse(
                id=s.get("id", 0),
                session_id=s["session_id"],
                user_id=user_id,
                topics=_normalize_json_dict(s.get("topics")),
                decisions=_normalize_json_dict(s.get("decisions")),
                unresolved=_normalize_json_dict(s.get("unresolved")),
                mood=s.get("mood"),
                summary_text=s["summary_text"],
                created_at=s["created_at"],
            )
            for s in summaries
        ]
    except Exception as e:
        logger.error(f"Failed to list summaries: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve summaries")


@router.delete("/memory/summaries/{session_id}", summary="Delete a session summary")
async def delete_summary(session_id: str) -> dict:
    """
    Delete a specific session summary.
    """
    if not db_service or not db_service.is_connected:
        raise HTTPException(status_code=503, detail="Memory service unavailable")

    try:
        await db_service.delete_session_summary(session_id)
        return {"status": "deleted", "session_id": session_id}
    except Exception as e:
        logger.error(f"Failed to delete summary {session_id}: {e}")
        raise HTTPException(status_code=500, detail="Failed to delete summary")