"""Unit tests for 25-second Parakeet VAD safety flush and STT sample_rate forwarding."""

import asyncio
from typing import List, Tuple

import numpy as np
import pytest

from app.core.constants import STATE_THINKING, VAD_SILENCE, VAD_START
from app.pipeline.orchestrator import PipelineOrchestrator


class _StubVAD:
    def __init__(self, states: List[Tuple[bool, str]]):
        self._states = list(states)
        self.reset_calls = 0

    def reset_state(self) -> None:
        self.reset_calls += 1

    def process_frame(self, chunk: np.ndarray) -> float:
        return 0.9

    def detect_endpoint(self, prob: float, min_silence_duration_ms=None):
        if self._states:
            return self._states.pop(0)
        return (False, VAD_SILENCE)


class _StubParakeetOrWhisperSTT:
    def __init__(self, engine: str):
        self.engine = engine
        self.transcribe_calls: List[Tuple[np.ndarray, int]] = []

    async def transcribe(self, audio_f32: np.ndarray, sample_rate: int = 16000) -> str:
        self.transcribe_calls.append((audio_f32, sample_rate))
        return ""


class _StubOneArgSTT:
    def __init__(self):
        self.calls: List[np.ndarray] = []

    async def transcribe(self, audio_f32: np.ndarray) -> str:
        self.calls.append(audio_f32)
        return ""


class _StubLLM:
    async def generate_stream(self, messages, cancellation_token=None, **kwargs):
        if False:
            yield ""


class _StubTTS:
    async def synthesize(self, text: str, **kwargs) -> np.ndarray:
        return np.zeros(0, dtype=np.float32)


@pytest.mark.asyncio
async def test_parakeet_flushes_at_25_seconds_without_vad_end():
    # 781 * 512 + 128 == 400_000 samples (25 seconds at 16kHz)
    chunks = [np.full(512, 0.01, dtype=np.float32) for _ in range(781)]
    chunks.append(np.full(128, 0.01, dtype=np.float32))
    assert sum(len(c) for c in chunks) == 400_000

    states = [(True, VAD_START)] + [(False, "SPEAKING")] * (len(chunks) - 1)
    vad = _StubVAD(states)
    stt = _StubParakeetOrWhisperSTT(engine="parakeet")
    vad_events: List[Tuple[str, float]] = []
    state_changes: List[str] = []

    orchestrator = PipelineOrchestrator(
        vad=vad,
        stt=stt,
        llm=_StubLLM(),
        tts=_StubTTS(),
        on_vad_event=lambda ev, prob: vad_events.append((ev, prob)),
        on_state_change=lambda s: state_changes.append(s),
    )

    for chunk in chunks[:-1]:
        await orchestrator.process_audio_chunk(chunk)

    # Just before reaching 400,000 samples, no flush should have occurred yet
    assert len(orchestrator._speech_buffer) == 781
    assert vad.reset_calls == 0
    assert stt.transcribe_calls == []

    # Final chunk reaches 400,000 samples and triggers safety flush
    await orchestrator.process_audio_chunk(chunks[-1])
    await asyncio.sleep(0)

    assert orchestrator._speech_buffer == []
    assert vad.reset_calls == 1
    assert ("speech_end", 0.0) in vad_events
    assert STATE_THINKING in state_changes
    assert len(stt.transcribe_calls) == 1
    audio_sent, sample_rate = stt.transcribe_calls[0]
    assert len(audio_sent) == 400_000
    assert sample_rate == 16000


@pytest.mark.asyncio
async def test_whisper_does_not_flush_at_25_seconds_without_vad_end():
    chunks = [np.full(512, 0.01, dtype=np.float32) for _ in range(781)]
    chunks.append(np.full(128, 0.01, dtype=np.float32))
    assert sum(len(c) for c in chunks) == 400_000

    states = [(True, VAD_START)] + [(False, "SPEAKING")] * (len(chunks) - 1)
    vad = _StubVAD(states)
    stt = _StubParakeetOrWhisperSTT(engine="whisper")
    vad_events: List[Tuple[str, float]] = []

    orchestrator = PipelineOrchestrator(
        vad=vad,
        stt=stt,
        llm=_StubLLM(),
        tts=_StubTTS(),
        on_vad_event=lambda ev, prob: vad_events.append((ev, prob)),
    )

    for chunk in chunks:
        await orchestrator.process_audio_chunk(chunk)
    await asyncio.sleep(0)

    assert sum(len(c) for c in orchestrator._speech_buffer) == 400_000
    assert vad.reset_calls == 0
    assert ("speech_end", 0.0) not in vad_events
    assert stt.transcribe_calls == []


@pytest.mark.asyncio
async def test_one_arg_stt_stub_remains_compatible():
    vad = _StubVAD([])
    stt = _StubOneArgSTT()

    orchestrator = PipelineOrchestrator(
        vad=vad,
        stt=stt,
        llm=_StubLLM(),
        tts=_StubTTS(),
    )

    assert orchestrator._stt_accepts_sample_rate is False
    utterance = np.zeros(512, dtype=np.float32)
    await orchestrator._run_inference_pipeline(utterance)
    assert len(stt.calls) == 1
    assert len(stt.calls[0]) == 512
