"""Unit tests for resolve_call_session, sanitize_tts_text, and LLM override routing."""

from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock

import numpy as np
import pytest

from app.core.prompts import (
    PERSONA_PROMPTS,
    ResolvedCallSession,
    resolve_call_session,
)
from app.pipeline.orchestrator import PipelineOrchestrator, sanitize_tts_text
from app.services.memory_worker import MemoryWorker


class TestResolveCallSession:
    def test_default_mode_uses_default_prompt_and_persistence(self):
        resolved = resolve_call_session(
            "maya",
            {
                "nsfw_enabled": False,
                "base_url": "",
                "api_key": "",
                "model": "",
                "nsfw_model_override": "uncensored-model",
                "ephemeral_no_history": True,
                "pause_memory_writes": True,
            },
            default_base_url="http://127.0.0.1:8080",
            incognito=False,
            remember_details=True,
        )

        assert isinstance(resolved, ResolvedCallSession)
        assert resolved.base_url == "http://127.0.0.1:8080/v1"
        assert resolved.api_key == "local"
        assert resolved.model is None
        assert resolved.general_model is None
        assert resolved.system_prompt == PERSONA_PROMPTS["maya"]["default"]
        assert resolved.save_transcript is True
        assert resolved.write_memory is True

    def test_nsfw_mode_uses_nsfw_override_model_custom_prompt_and_ephemeral_flags(self):
        resolved = resolve_call_session(
            "miles",
            {
                "nsfw_enabled": True,
                "base_url": "https://api.example.com/v1/",
                "api_key": "  sk-secret  ",
                "model": "general-7b",
                "nsfw_model_override": "nsfw-70b",
                "ephemeral_no_history": True,
                "pause_memory_writes": True,
            },
            custom_nsfw_override="Custom adult prompt for Miles.",
            default_base_url="http://127.0.0.1:8080",
            incognito=False,
            remember_details=True,
        )

        assert resolved.base_url == "https://api.example.com/v1"
        assert resolved.api_key == "sk-secret"
        assert resolved.general_model == "general-7b"
        assert resolved.model == "nsfw-70b"
        assert resolved.system_prompt == "Custom adult prompt for Miles."
        assert resolved.save_transcript is False
        assert resolved.write_memory is False

    def test_nsfw_mode_falls_back_to_general_model_and_allows_persistence_when_disabled(self):
        resolved = resolve_call_session(
            "nora",
            {
                "nsfw_enabled": True,
                "base_url": "http://localhost:11434",
                "api_key": "",
                "model": "llama3.1",
                "nsfw_model_override": "",
                "ephemeral_no_history": False,
                "pause_memory_writes": False,
            },
            default_base_url="http://127.0.0.1:8080",
            incognito=False,
            remember_details=True,
        )

        assert resolved.base_url == "http://localhost:11434/v1"
        assert resolved.api_key == "local"
        assert resolved.general_model == "llama3.1"
        assert resolved.model == "llama3.1"
        assert resolved.system_prompt == PERSONA_PROMPTS["nora"]["nsfw"]
        assert resolved.save_transcript is True
        assert resolved.write_memory is True

    def test_incognito_forces_ephemeral_and_no_memory_writes(self):
        resolved = resolve_call_session(
            "maya",
            {"nsfw_enabled": False},
            incognito=True,
            remember_details=True,
        )

        assert resolved.save_transcript is False
        assert resolved.write_memory is False

    def test_remember_details_false_disables_write_memory_only(self):
        resolved = resolve_call_session(
            "maya",
            {"nsfw_enabled": False},
            incognito=False,
            remember_details=False,
        )

        assert resolved.save_transcript is True
        assert resolved.write_memory is False

    def test_unknown_persona_uses_fallback_in_default_mode(self):
        resolved = resolve_call_session(
            "custom_persona",
            {"nsfw_enabled": False},
            fallback_system_prompt="You are a custom persona.",
        )

        assert resolved.system_prompt == "You are a custom persona."


class TestSanitizeTtsText:
    def test_strips_asterisk_stage_directions(self):
        assert sanitize_tts_text("*laughs softly* Hey, how are you?") == "Hey, how are you?"

    def test_strips_bracket_stage_directions(self):
        assert sanitize_tts_text("Sure thing [sighs] let's do it.") == "Sure thing  let's do it."

    def test_strips_mixed_stage_directions(self):
        cleaned = sanitize_tts_text("*smiles* Hello there [pauses] good to hear you.")
        assert "*" not in cleaned
        assert "[" not in cleaned
        assert "]" not in cleaned
        assert "Hello there" in cleaned
        assert "good to hear you." in cleaned

    def test_empty_result_when_only_stage_directions(self):
        assert sanitize_tts_text("*laughs*") == ""
        assert sanitize_tts_text("[sighs deeply]") == ""
        assert sanitize_tts_text("  *chuckles*   [yawns]  ") == ""


@pytest.mark.asyncio
async def test_memory_worker_passes_llm_overrides_when_configured():
    recorded_calls: List[Dict[str, Any]] = []

    class _StubLLM:
        async def generate_stream(self, messages, cancellation_token=None, **kwargs):
            recorded_calls.append({"messages": messages, "kwargs": kwargs})
            if "summarizer" in messages[0]["content"]:
                yield '{"topics": [], "decisions": [], "unresolved": [], "mood": "calm", "summary_text": "ok"}'
            else:
                yield "[]"

    class _StubDB:
        add_session_summary = AsyncMock()
        get_user_facts = AsyncMock(return_value=[])
        add_fact = AsyncMock()
        update_fact = AsyncMock()

    worker = MemoryWorker(_StubLLM(), _StubDB())
    await worker.run_memory_tasks(
        "sess-1",
        "user-1",
        [{"role": "user", "content": "hi"}],
        extract_facts=True,
        base_url="https://api.example.com/v1",
        api_key="sk-test",
        model="gpt-4o-mini",
    )

    assert len(recorded_calls) == 2
    for call in recorded_calls:
        assert call["kwargs"] == {
            "base_url": "https://api.example.com/v1",
            "api_key": "sk-test",
            "model": "gpt-4o-mini",
        }


@pytest.mark.asyncio
async def test_orchestrator_sanitizes_tts_and_passes_llm_overrides():
    llm_calls: List[Dict[str, Any]] = []
    tts_calls: List[str] = []

    class _StubVAD:
        def reset_state(self):
            pass

    class _StubSTT:
        async def transcribe(self, audio):
            return "hello"

    class _StubLLM:
        async def generate_stream(self, messages, cancellation_token=None, **kwargs):
            llm_calls.append(kwargs)
            yield "*laughs* "
            yield "Hello there. "
            yield "[sighs]"

    class _StubTTS:
        async def synthesize(self, text: str, **kwargs):
            tts_calls.append(text)
            return np.full(10, 0.1, dtype=np.float32)

    orchestrator = PipelineOrchestrator(
        vad=_StubVAD(),
        stt=_StubSTT(),
        llm=_StubLLM(),
        tts=_StubTTS(),
        llm_base_url="https://api.example.com/v1",
        llm_api_key="sk-test",
        llm_model="custom-model",
    )

    await orchestrator._run_inference_pipeline(
        np.zeros(512, dtype=np.float32),
        conversation_history=[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
    )

    assert llm_calls == [{
        "base_url": "https://api.example.com/v1",
        "api_key": "sk-test",
        "model": "custom-model",
    }]
    assert tts_calls == ["Hello there."]
