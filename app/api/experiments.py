"""
TalkBuddy — Experiments settings, OpenAI-compatible LLM proxy, and persona prompt CRUD endpoints.
"""

import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from openai import AsyncOpenAI
from pydantic import BaseModel, StrictBool, StrictStr

from app.core.prompts import PERSONA_PROMPTS, get_persona_prompt, normalize_openai_base_url
from app.services.db_service import SQLiteService
from app.services.stt_service import STTEngine, STTManager

router = APIRouter()

# Global services (injected from main.py)
db_service: Optional[SQLiteService] = None
stt_service: Optional[STTManager] = None


def init_services(
    db: Optional[SQLiteService],
    stt: Optional[STTManager] = None,
) -> None:
    """Called by main.py to inject the SQLite database and STT manager services."""
    global db_service, stt_service
    db_service = db
    stt_service = stt


def _require_db() -> SQLiteService:
    """Return the initialized SQLiteService or raise HTTP 503."""
    if db_service is None or not db_service.is_connected:
        raise HTTPException(status_code=503, detail="Database service not initialized")
    return db_service


def _require_stt() -> STTManager:
    """Return the initialized STTManager or raise HTTP 503."""
    if stt_service is None:
        raise HTTPException(status_code=503, detail="STT service not initialized")
    return stt_service


def _require_persona(persona_id: str) -> Dict[str, str]:
    """Return default/adult prompt pair for persona_id or raise HTTP 404."""
    if persona_id not in PERSONA_PROMPTS:
        raise HTTPException(status_code=404, detail=f"Unknown persona: {persona_id}")
    return PERSONA_PROMPTS[persona_id]


async def _build_prompt_bundle(persona_id: str, db: SQLiteService) -> Dict[str, Optional[str]]:
    """Build the prompt bundle payload for a persona."""
    prompts = _require_persona(persona_id)
    override = await db.get_nsfw_prompt_override(persona_id)
    return {
        "default_prompt": prompts["default"],
        "nsfw_default_prompt": prompts["nsfw"],
        "custom_nsfw_override": override,
        "active_nsfw_prompt": get_persona_prompt(
            persona_id,
            mode="nsfw",
            custom_nsfw_override=override,
        ),
    }


class LLMModelsRequest(BaseModel):
    base_url: str
    api_key: Optional[str] = None


class LLMTestRequest(BaseModel):
    base_url: str
    api_key: Optional[str] = None
    model: Optional[str] = None


class PromptOverrideRequest(BaseModel):
    prompt: str


class ExperimentsSettingsUpdate(BaseModel):
    base_url: Optional[StrictStr] = None
    api_key: Optional[StrictStr] = None
    model: Optional[StrictStr] = None
    nsfw_enabled: Optional[StrictBool] = None
    nsfw_confirmed: Optional[StrictBool] = None
    nsfw_model_override: Optional[StrictStr] = None
    ephemeral_no_history: Optional[StrictBool] = None
    pause_memory_writes: Optional[StrictBool] = None
    stt_engine: Optional[STTEngine] = None


class STTEngineUpdateRequest(BaseModel):
    engine: STTEngine


class STTEngineResponse(BaseModel):
    engine: STTEngine
    switched: bool
    load_ms: int


@router.get("/settings/experiments", summary="Get experiments settings")
async def get_experiments_settings() -> Dict[str, Any]:
    """Return persisted experiments settings merged over defaults."""
    db = _require_db()
    return await db.get_experiments_settings()


@router.put("/settings/experiments", summary="Update experiments settings")
async def save_experiments_settings(
    payload: ExperimentsSettingsUpdate,
) -> Dict[str, Any]:
    """Persist partial or full experiments settings updates."""
    db = _require_db()
    return await db.save_experiments_settings(payload.model_dump(exclude_unset=True))


@router.put(
    "/experiments/stt",
    response_model=STTEngineResponse,
    summary="Switch active STT engine",
)
async def switch_stt_engine(payload: STTEngineUpdateRequest) -> STTEngineResponse:
    """Switch the active STT engine and persist the choice on success."""
    db = _require_db()
    stt = _require_stt()
    try:
        switched, load_ms = await stt.set_engine(payload.engine)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to switch STT engine: {exc}",
        ) from exc
    await db.save_experiments_settings({"stt_engine": payload.engine})
    return STTEngineResponse(
        engine=payload.engine,
        switched=switched,
        load_ms=load_ms,
    )


@router.post("/llm/models", summary="List models from an OpenAI-compatible endpoint")
async def list_llm_models(request: LLMModelsRequest) -> Dict[str, List[str]]:
    """Query /v1/models on the target OpenAI-compatible server."""
    normalized = normalize_openai_base_url(request.base_url)
    if not normalized:
        raise HTTPException(status_code=400, detail="base_url is required")

    client = AsyncOpenAI(
        base_url=normalized,
        api_key=(request.api_key or "").strip() or "local",
        timeout=10.0,
    )
    try:
        resp = await client.models.list()
        return {"models": [m.id for m in resp.data]}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to list models: {exc}") from exc
    finally:
        await client.close()


@router.post("/llm/test", summary="Test connection and measure TTFT on an OpenAI-compatible endpoint")
async def test_llm_connection(request: LLMTestRequest) -> Dict[str, Any]:
    """Stream a 1-token test completion and measure time-to-first-token in ms."""
    normalized = normalize_openai_base_url(request.base_url)
    if not normalized:
        return {"ok": False, "ttft_ms": None, "error": "base_url is required"}

    client = AsyncOpenAI(
        base_url=normalized,
        api_key=(request.api_key or "").strip() or "local",
        timeout=10.0,
    )
    start = time.perf_counter()
    try:
        stream = await client.chat.completions.create(
            model=(request.model or "").strip() or "local-model",
            messages=[{"role": "user", "content": "Say hi"}],
            max_tokens=1,
            stream=True,
        )
        ttft_ms: Optional[int] = None
        async for _ in stream:
            ttft_ms = int((time.perf_counter() - start) * 1000)
            break
        if ttft_ms is None:
            ttft_ms = int((time.perf_counter() - start) * 1000)
        return {"ok": True, "ttft_ms": ttft_ms, "error": None}
    except Exception as exc:
        return {"ok": False, "ttft_ms": None, "error": str(exc)}
    finally:
        await client.close()


@router.get("/prompts/{persona_id}", summary="Get persona prompt bundle")
async def get_persona_prompts(persona_id: str) -> Dict[str, Optional[str]]:
    """Return default, nsfw default, custom override, and active nsfw prompt for a persona."""
    db = _require_db()
    return await _build_prompt_bundle(persona_id, db)


@router.put("/prompts/{persona_id}/nsfw", summary="Save custom adult prompt override")
async def put_persona_nsfw_override(
    persona_id: str,
    request: PromptOverrideRequest,
) -> Dict[str, Optional[str]]:
    """Persist a custom adult prompt override for a persona."""
    _require_persona(persona_id)
    if not request.prompt.strip():
        raise HTTPException(status_code=422, detail="Prompt must not be empty")
    db = _require_db()
    await db.save_nsfw_prompt_override(persona_id, request.prompt)
    return await _build_prompt_bundle(persona_id, db)


@router.delete("/prompts/{persona_id}/nsfw", summary="Delete custom adult prompt override")
async def delete_persona_nsfw_override(persona_id: str) -> Dict[str, Optional[str]]:
    """Remove a custom adult prompt override for a persona."""
    _require_persona(persona_id)
    db = _require_db()
    await db.delete_nsfw_prompt_override(persona_id)
    return await _build_prompt_bundle(persona_id, db)
