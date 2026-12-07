"""
TalkBuddy — REST chat request/response Pydantic models.
"""

from typing import Optional

from pydantic import BaseModel, Field


class TextChatRequest(BaseModel):
    """Request for POST /api/v1/text/chat."""
    message: str = Field(..., min_length=1, description="User's text message")
    session_id: Optional[str] = Field(default=None, description="Session ID (auto-generated if not provided)")
    stream_audio: bool = Field(default=False, description="Whether to return audio in addition to text")
    voice: Optional[str] = Field(default=None, description="Kokoro voice override (e.g., af_heart)")


class TextChatResponse(BaseModel):
    """Response for POST /api/v1/text/chat (non-streaming)."""
    session_id: str
    user_message: str
    assistant_message: str
    audio_included: bool = Field(default=False, description="True if audio stream was requested")


class SessionCreateRequest(BaseModel):
    """Request for POST /api/v1/sessions."""
    session_id: Optional[str] = Field(default=None, description="Custom session ID (auto-generated if None)")
    system_prompt: Optional[str] = Field(default=None, description="Custom system prompt")
    user_id: Optional[str] = Field(default=None, description="User ID for memory persistence (default: 'default_user')")


class SessionResponse(BaseModel):
    """Response for session endpoints."""
    session_id: str
    created_at: float
    last_activity: float
    message_count: int
    system_prompt: str
    user_id: str = "default_user"


class SessionHistoryResponse(BaseModel):
    """Response for GET /api/v1/sessions/{id}."""
    session_id: str
    created_at: float
    last_activity: float
    system_prompt: str
    user_id: str = "default_user"
    history: list[dict[str, str]]  # List of {role, content} messages


class PastSessionMessage(BaseModel):
    """A persisted message within a past session transcript."""
    role: str
    content: str
    timestamp: float


class PastSessionResponse(BaseModel):
    """Response for GET /api/v1/sessions/history."""
    session_id: str
    persona_id: Optional[str] = None
    persona_name: Optional[str] = None
    created_at: float
    ended_at: Optional[float] = None
    duration_seconds: float = 0.0
    summary_text: Optional[str] = None
    topics: dict = Field(default_factory=dict)
    transcript: list[PastSessionMessage] = Field(default_factory=list)


# --- Memory Management Schemas ---

class MemoryFactCreate(BaseModel):
    """Request to create a long-term memory fact."""
    user_id: str = "default_user"
    fact_text: str = Field(..., min_length=1)
    category: str = Field(default="personal")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    source_session_id: Optional[str] = None


class MemoryFactUpdate(BaseModel):
    """Request to update a long-term memory fact."""
    fact_text: Optional[str] = None
    category: Optional[str] = None
    confidence: Optional[float] = None


class MemoryFactResponse(BaseModel):
    """Response for memory fact endpoints."""
    id: int
    user_id: str
    fact_text: str
    category: str
    confidence: float
    source_session_id: Optional[str] = None
    created_at: float
    updated_at: float


class MemorySummaryResponse(BaseModel):
    """Response for session summary endpoints."""
    id: int
    session_id: str
    user_id: str
    topics: dict
    decisions: dict
    unresolved: dict
    mood: Optional[str] = None
    summary_text: str
    created_at: float
