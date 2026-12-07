"""
TalkBuddy — Async queue pipeline orchestrator.
Wires VAD → STT → LLM → Chunker → TTS stages together using asyncio.Queue.
Each stage runs concurrently: TTS starts on Sentence 1 while LLM generates Sentence 2.
"""

import asyncio
import inspect
import re
from typing import AsyncGenerator, Callable, Dict, List, Optional

import numpy as np

from app.core.constants import (
    VAD_END,
    VAD_FRAME_SAMPLES,
    VAD_START,
    STATE_LISTENING,
    STATE_SPEAKING,
    STATE_THINKING,
)
from app.core.logging import get_logger
from app.pipeline.chunker import SentenceChunker
from app.pipeline.interruption import CancellationToken, InterruptionCoordinator
from app.services.llm_service import LLMService
from app.services.stt_service import STTService
from app.services.tts_service import TTSService
from app.services.vad_service import VADService

logger = get_logger()

PARAKEET_MAX_UTTERANCE_SAMPLES = 25 * 16000


def sanitize_tts_text(text: str) -> str:
    """Strip inline stage directions like *laughs* or [sighs] before TTS synthesis."""
    return re.sub(r"\*[^*]+\*|\[[^\]]+\]", "", text).strip()


class PipelineOrchestrator:
    """
    Manages the full voice pipeline for a single session.
    Coordinates VAD → STT → LLM → TTS and handles barge-in interruption.
    """

    def __init__(
        self,
        vad: VADService,
        stt: STTService,
        llm: LLMService,
        tts: TTSService,
        on_state_change: Optional[Callable[[str], None]] = None,
        on_transcript: Optional[Callable[[str], None]] = None,
        on_llm_chunk: Optional[Callable[[str], None]] = None,
        on_interrupted: Optional[Callable[[], None]] = None,
        on_vad_event: Optional[Callable[[str, float], None]] = None,
        conversation_history_provider: Optional[Callable[[], List[Dict[str, str]]]] = None,
        tts_speed: Optional[float] = None,
        vad_min_silence_ms: Optional[int] = None,
        allow_barge_in: bool = True,
        llm_base_url: Optional[str] = None,
        llm_api_key: Optional[str] = None,
        llm_model: Optional[str] = None,
    ):
        self.vad = vad
        self.stt = stt
        self.llm = llm
        self.tts = tts

        # Callbacks for WebSocket/REST event propagation
        self.on_state_change = on_state_change
        self.on_transcript = on_transcript
        self.on_llm_chunk = on_llm_chunk
        self.on_interrupted = on_interrupted
        self.on_vad_event = on_vad_event
        self.conversation_history_provider = conversation_history_provider

        # Per-session overrides
        self.tts_speed = tts_speed
        self.vad_min_silence_ms = vad_min_silence_ms
        self.allow_barge_in = allow_barge_in
        self.llm_base_url = llm_base_url
        self.llm_api_key = llm_api_key
        self.llm_model = llm_model

        # Pipeline state
        self._state = STATE_LISTENING
        self._speech_buffer: List[np.ndarray] = []
        self._coordinator = InterruptionCoordinator()
        self._audio_out_queue: asyncio.Queue[Optional[np.ndarray]] = asyncio.Queue()
        try:
            self._stt_accepts_sample_rate = (
                "sample_rate" in inspect.signature(self.stt.transcribe).parameters
            )
        except (ValueError, TypeError):
            self._stt_accepts_sample_rate = False

    def _set_state(self, new_state: str) -> None:
        """Update agent state and notify via callback."""
        if self._state != new_state:
            self._state = new_state
            logger.debug(f"Agent state: {new_state}")
            if self.on_state_change:
                self.on_state_change(new_state)

    def interrupt(self) -> None:
        """
        Trigger a barge-in interrupt.
        Cancels current generation and purges the audio output queue.
        """
        logger.info("Barge-in detected — interrupting pipeline")
        self._coordinator.interrupt()
        self._drain_audio_queue()
        if self.on_interrupted:
            self.on_interrupted()
        self._set_state(STATE_LISTENING)
        self.vad.reset_state()

    def _drain_audio_queue(self) -> None:
        """Empty the audio output queue immediately."""
        while not self._audio_out_queue.empty():
            try:
                self._audio_out_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def process_audio_chunk(self, audio_chunk: np.ndarray) -> None:
        """
        Feed a 512-sample PCM chunk through the VAD stage.
        Accumulates speech into a buffer and triggers the STT→LLM→TTS
        pipeline when a complete utterance is detected.

        Args:
            audio_chunk: Float32 numpy array, 512 samples at 16kHz
        """
        if self._state == STATE_SPEAKING and not self.allow_barge_in:
            # Barge-in disabled: keep VAD hysteresis clean and ignore audio while speaking
            self.vad.reset_state()
            return

        prob = self.vad.process_frame(audio_chunk)
        changed, state = self.vad.detect_endpoint(
            prob, min_silence_duration_ms=self.vad_min_silence_ms
        )

        if state in (VAD_START, "SPEAKING"):
            # Buffer ongoing speech audio
            self._speech_buffer.append(audio_chunk)

            if state == VAD_START:
                # Barge-in: interrupt if agent is currently speaking
                if self._state == STATE_SPEAKING:
                    self.interrupt()
                self._set_state(STATE_LISTENING)
                if self.on_vad_event:
                    self.on_vad_event("speech_start", prob)

            if (
                getattr(self.stt, "engine", "whisper") == "parakeet"
                and sum(len(c) for c in self._speech_buffer) >= PARAKEET_MAX_UTTERANCE_SAMPLES
            ):
                # Parakeet TDT has a 25s safety cap; flush buffer before memory/latency degradation
                if self.on_vad_event:
                    self.on_vad_event("speech_end", 0.0)
                utterance = np.concatenate(self._speech_buffer)
                self._speech_buffer = []
                self.vad.reset_state()
                self._set_state(STATE_THINKING)
                asyncio.create_task(self._run_inference_pipeline(utterance))

        elif state == VAD_END and self._speech_buffer:
            # Full utterance collected — run STT → LLM → TTS
            if self.on_vad_event:
                self.on_vad_event("speech_end", 0.0)
            utterance = np.concatenate(self._speech_buffer)
            self._speech_buffer = []
            self._set_state(STATE_THINKING)
            asyncio.create_task(self._run_inference_pipeline(utterance))

    async def _run_inference_pipeline(
        self,
        utterance: np.ndarray,
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> None:
        """
        Run the full STT → LLM → TTS pipeline for one utterance.
        Each stage is pipelined: TTS starts as soon as the first sentence is ready.

        Args:
            utterance: Float32 audio array of the full user utterance
            conversation_history: LLM conversation messages (with system prompt)
        """
        import time
        pipeline_start = time.perf_counter()

        token = self._coordinator.get_current_token()

        # --- Stage 1: STT ---
        stt_start = time.perf_counter()
        try:
            if self._stt_accepts_sample_rate:
                user_text = await self.stt.transcribe(utterance, sample_rate=16000)
            else:
                user_text = await self.stt.transcribe(utterance)
        except Exception as e:
            logger.error(f"STT error: {e}")
            self._set_state(STATE_LISTENING)
            return
        stt_duration = time.perf_counter() - stt_start
        logger.info(f"⏱️ STT took {stt_duration*1000:.0f}ms")

        if not user_text:
            logger.debug("STT returned empty transcript, skipping")
            self._set_state(STATE_LISTENING)
            return

        if self.on_transcript:
            self.on_transcript(user_text)

        # --- Stage 2: LLM streaming → Sentence Chunking → TTS ---
        if conversation_history:
            messages = conversation_history
        elif self.conversation_history_provider:
            if inspect.iscoroutinefunction(self.conversation_history_provider) or inspect.isawaitable(self.conversation_history_provider):
                messages = await self.conversation_history_provider()
            else:
                res = self.conversation_history_provider()
                if inspect.isawaitable(res):
                    messages = await res
                else:
                    messages = res
        else:
            messages = []
        chunker = SentenceChunker()
        self._set_state(STATE_SPEAKING)

        llm_first_token_time = None
        tts_first_audio_time = None
        token_count = 0

        llm_kwargs: Dict[str, str] = {}
        if self.llm_base_url is not None:
            llm_kwargs["base_url"] = self.llm_base_url
        if self.llm_api_key is not None:
            llm_kwargs["api_key"] = self.llm_api_key
        if self.llm_model is not None:
            llm_kwargs["model"] = self.llm_model

        try:
            async for llm_token in self.llm.generate_stream(messages, token, **llm_kwargs):
                if token.is_cancelled():
                    break

                token_count += 1
                if llm_first_token_time is None:
                    llm_first_token_time = time.perf_counter()
                    logger.info(f"⏱️ LLM first token took {(llm_first_token_time - stt_start)*1000:.0f}ms")

                # Notify subscribers of each text chunk (e.g. for WebSocket)
                if self.on_llm_chunk:
                    self.on_llm_chunk(llm_token)

                # Feed token to chunker and synthesize completed sentences
                sentences = chunker.add_token(llm_token)
                for sentence in sentences:
                    if token.is_cancelled():
                        break
                    cleaned = sanitize_tts_text(sentence)
                    if not cleaned:
                        continue
                    tts_start = time.perf_counter()
                    await self._synthesize_and_enqueue(cleaned, token)
                    if tts_first_audio_time is None:
                        tts_first_audio_time = time.perf_counter()
                        ttfa = (tts_first_audio_time - pipeline_start) * 1000
                        logger.info(f"🎯 TTFA (Time-To-First-Audio): {ttfa:.0f}ms")

            # Flush any remaining text in the buffer
            if not token.is_cancelled():
                for sentence in chunker.flush():
                    cleaned = sanitize_tts_text(sentence)
                    if not cleaned:
                        continue
                    await self._synthesize_and_enqueue(cleaned, token)

            total_duration = time.perf_counter() - pipeline_start
            logger.info(f"⏱️ Total pipeline: {total_duration*1000:.0f}ms, tokens: {token_count}")

        except Exception as e:
            logger.error(f"LLM/TTS pipeline error: {e}")
        finally:
            # Signal end of audio stream
            await self._audio_out_queue.put(None)
            if not token.is_cancelled():
                self._set_state(STATE_LISTENING)

    async def speak_text(self, text: str, voice: Optional[str] = None) -> None:
        """
        Synthesize and stream an arbitrary text utterance (e.g. server-initiated
        opening greeting) into the audio output queue, respecting barge-in
        cancellation.

        Args:
            text: Text to speak
            voice: Optional Kokoro voice override for this utterance
        """
        if not text or not text.strip():
            return

        token = self._coordinator.get_current_token()
        chunker = SentenceChunker()
        self._set_state(STATE_SPEAKING)

        try:
            if self.on_llm_chunk:
                self.on_llm_chunk(text)
            sentences = chunker.add_token(text) + chunker.flush()
            for sentence in sentences:
                if token.is_cancelled():
                    break
                cleaned = sanitize_tts_text(sentence)
                if not cleaned:
                    continue
                await self._synthesize_and_enqueue(cleaned, token, voice=voice)
        except Exception as e:
            logger.error(f"speak_text pipeline error: {e}")
        finally:
            await self._audio_out_queue.put(None)
            if not token.is_cancelled():
                self._set_state(STATE_LISTENING)

    async def _synthesize_and_enqueue(
        self,
        sentence: str,
        token: CancellationToken,
        voice: Optional[str] = None,
    ) -> None:
        """
        Synthesize a sentence to audio and place it in the output queue.

        Args:
            sentence: Text sentence to synthesize
            token: Cancellation token to abort early
            voice: Optional voice ID override
        """
        if token.is_cancelled():
            return
        try:
            kwargs = {"speed": self.tts_speed}
            if voice is not None:
                kwargs["voice"] = voice
            audio = await self.tts.synthesize(sentence, **kwargs)
            if not token.is_cancelled() and len(audio) > 0:
                await self._audio_out_queue.put(audio)
        except Exception as e:
            logger.error(f"TTS synthesis error for '{sentence[:40]}': {e}")

    async def audio_output_stream(self) -> AsyncGenerator[np.ndarray, None]:
        """
        Async generator yielding synthesized audio chunks as they become ready.
        Yields None to signal end of current turn, then continues for next turn.
        """
        while True:
            chunk = await self._audio_out_queue.get()
            yield chunk
            # Don't break on None - yield it and continue for next turn
