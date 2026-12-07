"""
TalkBuddy — Speech-to-Text engines and dual-engine STTManager.
Supports Whisper (whisper.cpp or faster-whisper) and Parakeet TDT (onnx-asr).
"""

import asyncio
import gc
import inspect
import time
from typing import Literal, Optional, Tuple, Union

import numpy as np

from app.core.config import STTSettings
from app.core.logging import get_logger
from app.services.whisper_cpp_service import WhisperCppService
from app.utils.executor import get_stt_executor

logger = get_logger()

STTEngine = Literal["whisper", "parakeet"]
_VALID_ENGINES = ("whisper", "parakeet")


def _normalize_audio_f32(audio_f32: np.ndarray) -> np.ndarray:
    """Convert audio array to contiguous 1D mono float32."""
    arr = np.asarray(audio_f32, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1, dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _load_whisper_model(settings: STTSettings):
    """Load a faster-whisper CTranslate2 WhisperModel."""
    from faster_whisper import WhisperModel

    logger.info(f"Loading STT model: {settings.model_size}")
    logger.info(f"Device: {settings.device}, Compute: {settings.compute_type}")

    model = WhisperModel(
        model_size_or_path=settings.model_size,
        device=settings.device,
        compute_type=settings.compute_type,
        cpu_threads=8,
        num_workers=2,
    )
    logger.info("STT model loaded successfully")
    return model


def _transcribe_whisper_model(model, settings: STTSettings, audio_data: np.ndarray) -> str:
    """Synchronous faster-whisper transcription — runs in a worker thread."""
    segments, info = model.transcribe(
        audio=audio_data,
        beam_size=settings.beam_size,
        language=settings.language,
        vad_filter=False,  # We already ran Silero VAD upstream
        condition_on_previous_text=False,
    )
    text = " ".join(segment.text for segment in segments).strip()
    logger.debug(f"Transcribed ({info.duration:.1f}s audio): {text}")
    return text


class FasterWhisperAdapter:
    """Adapter for faster-whisper (CTranslate2) STT."""

    def __init__(self, settings: STTSettings):
        self.settings = settings
        self._model = None

    def load(self) -> None:
        """Load the faster-whisper model."""
        self._model = _load_whisper_model(self.settings)

    def unload(self) -> None:
        """Release the faster-whisper model reference."""
        if self._model is not None:
            logger.info("Unloading faster-whisper STT model")
            self._model = None

    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._model is not None

    async def transcribe(self, audio_f32: np.ndarray, sample_rate: int = 16000) -> str:
        """Async non-blocking transcription via dedicated STT executor."""
        if self._model is None:
            raise RuntimeError("FasterWhisperAdapter not loaded. Call load() first.")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            get_stt_executor(),
            _transcribe_whisper_model,
            self._model,
            self.settings,
            audio_f32,
        )


class ParakeetAdapter:
    """Adapter for NVIDIA Parakeet TDT 0.6B v2 (int8) via onnx-asr."""

    MODEL_ID = "nemo-parakeet-tdt-0.6b-v2"

    def __init__(self):
        self._model = None

    def load(self) -> None:
        """Load the Parakeet ONNX model."""
        import onnx_asr

        logger.info(f"Loading Parakeet STT model: {self.MODEL_ID} (int8)")
        self._model = onnx_asr.load_model(self.MODEL_ID, quantization="int8")
        logger.info("Parakeet STT model loaded successfully")

    def unload(self) -> None:
        """Release the Parakeet model reference."""
        if self._model is not None:
            logger.info("Unloading Parakeet STT model")
            self._model = None

    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._model is not None

    def _recognize_sync(self, audio_f32: np.ndarray, sample_rate: int) -> str:
        if self._model is None:
            raise RuntimeError("ParakeetAdapter not loaded. Call load() first.")
        result = self._model.recognize(audio_f32, sample_rate=sample_rate)
        return str(result).strip()

    async def transcribe(self, audio_f32: np.ndarray, sample_rate: int = 16000) -> str:
        """Async non-blocking transcription via dedicated STT executor."""
        if self._model is None:
            raise RuntimeError("ParakeetAdapter not loaded. Call load() first.")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            get_stt_executor(),
            self._recognize_sync,
            audio_f32,
            sample_rate,
        )


class STTManager:
    """
    Single-active-model coordinator for Whisper and Parakeet STT engines.
    Ensures at most one engine is loaded in memory at any time.
    """

    def __init__(self, settings: STTSettings, initial_engine: STTEngine = "whisper"):
        if initial_engine not in _VALID_ENGINES:
            raise ValueError(f"Unsupported STT engine: {initial_engine!r}")
        self.settings = settings
        self._engine: STTEngine = initial_engine
        self._lock = asyncio.Lock()
        self._adapter: Union[WhisperCppService, FasterWhisperAdapter, ParakeetAdapter] = (
            self._build_adapter(initial_engine)
        )

    def _build_adapter(
        self, engine: STTEngine
    ) -> Union[WhisperCppService, FasterWhisperAdapter, ParakeetAdapter]:
        if engine == "parakeet":
            return ParakeetAdapter()
        if engine == "whisper":
            if self.settings.backend == "whisper.cpp":
                return WhisperCppService(self.settings)
            return FasterWhisperAdapter(self.settings)
        raise ValueError(f"Unsupported STT engine: {engine!r}")

    @staticmethod
    def _load_adapter(
        adapter: Union[WhisperCppService, FasterWhisperAdapter, ParakeetAdapter]
    ) -> None:
        if hasattr(adapter, "load"):
            adapter.load()
        else:
            adapter.initialize()

    @property
    def engine(self) -> STTEngine:
        """Currently selected STT engine."""
        return self._engine

    @property
    def is_loaded(self) -> bool:
        """Check if the active adapter is loaded."""
        return self._adapter is not None and self._adapter.is_loaded

    async def initialize(self, engine: Optional[STTEngine] = None) -> int:
        """Load the target adapter and run a 0.5s silent warmup."""
        target: STTEngine = engine if engine is not None else self._engine
        if target not in _VALID_ENGINES:
            raise ValueError(f"Unsupported STT engine: {target!r}")

        async with self._lock:
            if self._adapter is None or target != self._engine:
                if self._adapter is not None and self._adapter.is_loaded:
                    self._adapter.unload()
                    gc.collect()
                self._adapter = self._build_adapter(target)
                self._engine = target

            start = time.perf_counter()
            if not self._adapter.is_loaded:
                await asyncio.to_thread(self._load_adapter, self._adapter)
            load_ms = int((time.perf_counter() - start) * 1000)

            try:
                warmup_audio = np.zeros(8000, dtype=np.float32)
                await self._adapter.transcribe(warmup_audio, sample_rate=16000)
            except Exception as exc:
                logger.warning(f"STT warmup failed for engine {self._engine!r}: {exc}")

        return load_ms

    async def set_engine(self, engine: STTEngine) -> Tuple[bool, int]:
        """Switch the active STT engine, unloading the previous one first."""
        if engine not in _VALID_ENGINES:
            raise ValueError(f"Unsupported STT engine: {engine!r}")

        async with self._lock:
            if self._adapter is not None and self._engine == engine and self._adapter.is_loaded:
                return (False, 0)

            was_loaded = self._adapter is not None and self._adapter.is_loaded
            if was_loaded:
                self._adapter.unload()
            gc.collect()

            new_adapter = self._build_adapter(engine)
            start = time.perf_counter()
            try:
                await asyncio.to_thread(self._load_adapter, new_adapter)
            except Exception:
                if was_loaded:
                    prev_adapter = self._build_adapter(self._engine)
                    try:
                        await asyncio.to_thread(self._load_adapter, prev_adapter)
                        self._adapter = prev_adapter
                    except Exception as rollback_exc:
                        logger.warning(
                            f"Failed to reload previous STT engine {self._engine!r} after switch error: {rollback_exc}"
                        )
                raise
            load_ms = int((time.perf_counter() - start) * 1000)

            self._adapter = new_adapter
            self._engine = engine
            return (True, load_ms)

    async def transcribe(self, audio_f32: np.ndarray, sample_rate: int = 16000) -> str:
        """Normalize audio and transcribe using the active STT adapter."""
        normalized = _normalize_audio_f32(audio_f32)
        async with self._lock:
            if self._adapter is None:
                self._adapter = self._build_adapter(self._engine)
            if not self._adapter.is_loaded:
                await asyncio.to_thread(self._load_adapter, self._adapter)
            return await self._adapter.transcribe(normalized, sample_rate=sample_rate)

    async def shutdown(self) -> None:
        """Unload active adapter and reclaim memory."""
        async with self._lock:
            if self._adapter is not None:
                if inspect.iscoroutinefunction(getattr(self._adapter, "shutdown", None)):
                    await self._adapter.shutdown()
                elif self._adapter.is_loaded:
                    self._adapter.unload()
                self._adapter = None
            gc.collect()


class STTService:
    """
    Speech-to-Text service using faster-whisper (CTranslate2).
    Kept for backward compatibility.
    """

    def __init__(self, settings: STTSettings):
        self.settings = settings
        self._model = None

    def initialize(self) -> None:
        """Load the faster-whisper CTranslate2 model."""
        self._model = _load_whisper_model(self.settings)

    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._model is not None

    def _transcribe_sync(self, audio_data: np.ndarray) -> str:
        """Synchronous transcription — runs in a worker thread."""
        if self._model is None:
            raise RuntimeError("STTService not initialized. Call initialize() first.")
        return _transcribe_whisper_model(self._model, self.settings, audio_data)

    async def transcribe(self, audio_data: np.ndarray) -> str:
        """Async non-blocking transcription."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            get_stt_executor(),
            self._transcribe_sync,
            audio_data,
        )

    def shutdown(self) -> None:
        """Release model resources."""
        if self._model is not None:
            logger.info("Shutting down STT service")
            self._model = None
