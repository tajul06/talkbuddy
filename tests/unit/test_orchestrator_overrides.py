"""TalkBuddy — Unit tests for PipelineOrchestrator per-session overrides and speak_text."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from app.core.config import TTSSettings, VADSettings
from app.core.constants import (
    STATE_LISTENING,
    STATE_SPEAKING,
    VAD_END,
    VAD_FRAME_MS,
    VAD_FRAME_SAMPLES,
    VAD_SILENCE,
    VAD_SPEAKING,
    VAD_START,
)
from app.pipeline.orchestrator import PipelineOrchestrator
from app.services.tts_service import TTSService
from app.services.vad_service import VADService


def _make_mock_services():
    vad = MagicMock(spec=VADService)
    vad.process_frame.return_value = 0.0
    vad.detect_endpoint.return_value = (False, VAD_SILENCE)

    stt = MagicMock()
    stt.transcribe = AsyncMock(return_value="Hello there")

    llm = MagicMock()

    async def fake_stream(messages, token):
        yield "Hi friend."

    llm.generate_stream = fake_stream

    tts = MagicMock(spec=TTSService)
    tts.synthesize = AsyncMock(return_value=np.ones(480, dtype=np.float32))

    return vad, stt, llm, tts


@pytest.mark.asyncio
async def test_tts_speed_override_forwarded_to_synthesize():
    vad, stt, llm, tts = _make_mock_services()
    orchestrator = PipelineOrchestrator(
        vad=vad,
        stt=stt,
        llm=llm,
        tts=tts,
        tts_speed=1.15,
    )

    utterance = np.zeros(VAD_FRAME_SAMPLES, dtype=np.float32)
    await orchestrator._run_inference_pipeline(utterance, conversation_history=[])

    tts.synthesize.assert_awaited_once()
    call_kwargs = tts.synthesize.call_args.kwargs
    assert call_kwargs["speed"] == 1.15


@pytest.mark.asyncio
async def test_tts_service_synthesize_speed_override_and_default():
    settings = TTSSettings(speed=1.0, voice="af_heart")
    service = TTSService(settings)
    mock_pipeline = MagicMock(return_value=[("g", "p", np.ones(240, dtype=np.float32))])
    service._pipeline = mock_pipeline

    await service.synthesize("Hello", speed=1.25)
    assert mock_pipeline.call_args.kwargs["speed"] == 1.25

    await service.synthesize("Hello")
    assert mock_pipeline.call_args.kwargs["speed"] == 1.0


@pytest.mark.asyncio
async def test_vad_min_silence_ms_override_forwarded_to_detect_endpoint():
    vad, stt, llm, tts = _make_mock_services()
    vad.process_frame.return_value = 0.1
    vad.detect_endpoint.return_value = (False, VAD_SILENCE)

    orchestrator = PipelineOrchestrator(
        vad=vad,
        stt=stt,
        llm=llm,
        tts=tts,
        vad_min_silence_ms=600,
    )

    chunk = np.zeros(VAD_FRAME_SAMPLES, dtype=np.float32)
    await orchestrator.process_audio_chunk(chunk)

    vad.process_frame.assert_called_once_with(chunk)
    vad.detect_endpoint.assert_called_once_with(0.1, min_silence_duration_ms=600)


def test_vad_service_detect_endpoint_respects_min_silence_override():
    settings = VADSettings(threshold=0.5, min_speech_duration_ms=32, min_silence_duration_ms=350)
    vad = VADService(settings)

    # Trigger speech start
    changed, state = vad.detect_endpoint(0.9, min_silence_duration_ms=600)
    assert (changed, state) == (True, VAD_START)

    # 12 silent frames = 384ms (exceeds default 350ms, below 600ms override)
    frames_384ms = 384 // VAD_FRAME_MS
    for _ in range(frames_384ms):
        changed, state = vad.detect_endpoint(0.1, min_silence_duration_ms=600)
        assert (changed, state) == (False, VAD_SPEAKING)

    # Accumulate until >= 600ms total silence (19 * 32 = 608ms)
    remaining_frames = (608 // VAD_FRAME_MS) - frames_384ms
    for idx in range(remaining_frames):
        changed, state = vad.detect_endpoint(0.1, min_silence_duration_ms=600)
        if idx < remaining_frames - 1:
            assert (changed, state) == (False, VAD_SPEAKING)
        else:
            assert (changed, state) == (True, VAD_END)


@pytest.mark.asyncio
async def test_allow_barge_in_false_ignores_vad_start_while_speaking():
    vad, stt, llm, tts = _make_mock_services()
    vad.process_frame.return_value = 0.95
    vad.detect_endpoint.return_value = (True, VAD_START)

    states = []
    interrupted_calls = []
    vad_events = []

    orchestrator = PipelineOrchestrator(
        vad=vad,
        stt=stt,
        llm=llm,
        tts=tts,
        on_state_change=states.append,
        on_interrupted=lambda: interrupted_calls.append(True),
        on_vad_event=lambda s, p: vad_events.append((s, p)),
        allow_barge_in=False,
    )
    orchestrator._set_state(STATE_SPEAKING)
    states.clear()

    chunk = np.zeros(VAD_FRAME_SAMPLES, dtype=np.float32)
    await orchestrator.process_audio_chunk(chunk)

    assert interrupted_calls == []
    assert orchestrator._state == STATE_SPEAKING
    assert states == []
    assert orchestrator._speech_buffer == []
    assert vad_events == []


@pytest.mark.asyncio
async def test_allow_barge_in_true_interrupts_on_vad_start_while_speaking():
    vad, stt, llm, tts = _make_mock_services()
    vad.process_frame.return_value = 0.95
    vad.detect_endpoint.return_value = (True, VAD_START)

    interrupted_calls = []
    orchestrator = PipelineOrchestrator(
        vad=vad,
        stt=stt,
        llm=llm,
        tts=tts,
        on_interrupted=lambda: interrupted_calls.append(True),
        allow_barge_in=True,
    )
    orchestrator._set_state(STATE_SPEAKING)

    chunk = np.zeros(VAD_FRAME_SAMPLES, dtype=np.float32)
    await orchestrator.process_audio_chunk(chunk)

    assert interrupted_calls == [True]
    assert orchestrator._state == STATE_LISTENING


@pytest.mark.asyncio
async def test_speak_text_emits_events_synthesizes_audio_and_resets_state():
    vad, stt, llm, tts = _make_mock_services()
    expected_audio = np.full(240, 0.25, dtype=np.float32)
    tts.synthesize = AsyncMock(return_value=expected_audio)

    states = []
    chunks = []
    orchestrator = PipelineOrchestrator(
        vad=vad,
        stt=stt,
        llm=llm,
        tts=tts,
        on_state_change=states.append,
        on_llm_chunk=chunks.append,
        tts_speed=1.1,
    )

    await orchestrator.speak_text("Hello", voice="af_bella")

    assert states == [STATE_SPEAKING, STATE_LISTENING]
    assert chunks == ["Hello"]
    tts.synthesize.assert_awaited_once_with("Hello", speed=1.1, voice="af_bella")

    out1 = await orchestrator._audio_out_queue.get()
    out2 = await orchestrator._audio_out_queue.get()
    assert np.array_equal(out1, expected_audio)
    assert out2 is None


@pytest.mark.asyncio
async def test_speak_text_interrupt_mid_stream_cancels_cleanly():
    vad, stt, llm, tts = _make_mock_services()

    synthesize_calls = []
    first_started = asyncio.Event()
    allow_first_finish = asyncio.Event()

    async def slow_synthesize(text, **kwargs):
        synthesize_calls.append(text)
        if len(synthesize_calls) == 1:
            first_started.set()
            await allow_first_finish.wait()
        return np.ones(120, dtype=np.float32)

    tts.synthesize = slow_synthesize

    states = []
    interrupted_calls = []
    orchestrator = PipelineOrchestrator(
        vad=vad,
        stt=stt,
        llm=llm,
        tts=tts,
        on_state_change=states.append,
        on_interrupted=lambda: interrupted_calls.append(True),
    )

    greeting = "Welcome back to TalkBuddy! How can I help you today?"
    task = asyncio.create_task(orchestrator.speak_text(greeting))
    await first_started.wait()

    orchestrator.interrupt()
    allow_first_finish.set()
    await task

    assert interrupted_calls == [True]
    assert len(synthesize_calls) == 1  # Second sentence was never synthesized
    assert orchestrator._state == STATE_LISTENING
    # Cancelled audio should NOT be enqueued; only the end-of-turn None sentinel remains
    queued = []
    while not orchestrator._audio_out_queue.empty():
        queued.append(await orchestrator._audio_out_queue.get())
    assert queued == [None]


@pytest.mark.asyncio
async def test_allow_barge_in_false_keeps_vad_triggered_false_while_speaking():
    settings = VADSettings(threshold=0.5, min_speech_duration_ms=32, min_silence_duration_ms=350)
    vad = VADService(settings)
    vad.process_frame = MagicMock(return_value=0.95)
    _, stt, llm, tts = _make_mock_services()

    vad_events = []
    orchestrator = PipelineOrchestrator(
        vad=vad,
        stt=stt,
        llm=llm,
        tts=tts,
        on_vad_event=lambda s, p: vad_events.append((s, p)),
        allow_barge_in=False,
    )
    orchestrator._set_state(STATE_SPEAKING)

    chunk = np.zeros(VAD_FRAME_SAMPLES, dtype=np.float32)
    await orchestrator.process_audio_chunk(chunk)
    await orchestrator.process_audio_chunk(chunk)

    assert vad._triggered is False
    vad.process_frame.assert_not_called()
    assert vad_events == []

    # Once back to LISTENING, next speech chunk triggers VAD_START cleanly without clipping
    orchestrator._set_state(STATE_LISTENING)
    await orchestrator.process_audio_chunk(chunk)
    assert vad._triggered is True
    assert vad_events == [("speech_start", 0.95)]


@pytest.mark.asyncio
async def test_speak_text_enqueues_none_sentinel_if_on_llm_chunk_raises():
    vad, stt, llm, tts = _make_mock_services()

    def failing_chunk_cb(_text: str) -> None:
        raise RuntimeError("ws closed")

    states = []
    orchestrator = PipelineOrchestrator(
        vad=vad,
        stt=stt,
        llm=llm,
        tts=tts,
        on_state_change=states.append,
        on_llm_chunk=failing_chunk_cb,
    )

    await orchestrator.speak_text("Hello")

    assert states == [STATE_SPEAKING, STATE_LISTENING]
    assert await orchestrator._audio_out_queue.get() is None
