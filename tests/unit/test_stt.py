"""TalkBuddy — STT unit tests."""

import sys
from types import ModuleType
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

from app.core.config import STTSettings
from app.services.stt_service import (
    FasterWhisperAdapter,
    ParakeetAdapter,
    STTManager,
    STTService,
    _normalize_audio_f32,
)
from app.services.whisper_cpp_service import WhisperCppService


class TestNormalizeAudioF32:
    def test_1d_float32_preserved_contiguous(self):
        audio = np.array([0.1, -0.2, 0.3], dtype=np.float32)
        out = _normalize_audio_f32(audio)
        assert out.dtype == np.float32
        assert out.ndim == 1
        assert out.flags["C_CONTIGUOUS"]
        np.testing.assert_allclose(out, audio)

    def test_2d_multichannel_averaged_to_1d_mono(self):
        # 4 samples, 2 channels
        stereo = np.array(
            [[0.2, 0.6], [-0.4, 0.0], [0.5, 0.5], [1.0, -1.0]],
            dtype=np.float64,
        )
        out = _normalize_audio_f32(stereo)
        assert out.dtype == np.float32
        assert out.ndim == 1
        assert out.shape == (4,)
        assert out.flags["C_CONTIGUOUS"]
        np.testing.assert_allclose(out, np.array([0.4, -0.2, 0.5, 0.0], dtype=np.float32))

    def test_non_contiguous_slice_becomes_contiguous_float32(self):
        base = np.arange(10, dtype=np.float64)
        sliced = base[::2]
        assert not sliced.flags["C_CONTIGUOUS"]
        out = _normalize_audio_f32(sliced)
        assert out.dtype == np.float32
        assert out.ndim == 1
        assert out.flags["C_CONTIGUOUS"]
        np.testing.assert_allclose(out, np.array([0.0, 2.0, 4.0, 6.0, 8.0], dtype=np.float32))


class TestWhisperCppService:
    @pytest.mark.asyncio
    async def test_transcribe_accepts_sample_rate_and_unload(self):
        settings = STTSettings(backend="whisper.cpp")
        svc = WhisperCppService(settings)
        svc.initialize()
        assert svc.is_loaded

        mock_resp = MagicMock()
        mock_resp.json.return_value = {"text": "hello world"}
        mock_resp.raise_for_status = MagicMock()
        svc._client.post = AsyncMock(return_value=mock_resp)

        audio = np.zeros(1600, dtype=np.float32)
        text = await svc.transcribe(audio, sample_rate=16000)
        assert text == "hello world"
        svc._client.post.assert_awaited_once()

        svc.unload()
        assert not svc.is_loaded


class TestSTTManagerWhisperDelegation:
    def test_whisper_cpp_backend_selected(self):
        settings = STTSettings(backend="whisper.cpp")
        mgr = STTManager(settings=settings, initial_engine="whisper")
        assert mgr.engine == "whisper"
        assert isinstance(mgr._adapter, WhisperCppService)

    def test_faster_whisper_backend_selected(self):
        settings = STTSettings(backend="faster-whisper")
        mgr = STTManager(settings=settings, initial_engine="whisper")
        assert mgr.engine == "whisper"
        assert isinstance(mgr._adapter, FasterWhisperAdapter)


class TestSTTManagerLifecycleAndSwitching:
    @pytest.mark.asyncio
    async def test_initialize_loads_adapter_and_runs_warmup(self):
        settings = STTSettings(backend="whisper.cpp")
        mgr = STTManager(settings=settings, initial_engine="whisper")

        with patch.object(WhisperCppService, "initialize", autospec=True) as mock_init, \
             patch.object(WhisperCppService, "transcribe", new_callable=AsyncMock) as mock_tx:
            mock_init.side_effect = lambda self: setattr(self, "_client", MagicMock())
            mock_tx.return_value = ""
            load_ms = await mgr.initialize()

        assert isinstance(load_ms, int)
        assert load_ms >= 0
        mock_init.assert_called_once()
        mock_tx.assert_awaited_once()
        warmup_arg = mock_tx.call_args[0][0]
        assert warmup_arg.shape == (8000,)
        assert warmup_arg.dtype == np.float32

    @pytest.mark.asyncio
    async def test_set_engine_parakeet_unloads_previous_collects_gc_and_loads_onnx(self):
        settings = STTSettings(backend="whisper.cpp")
        mgr = STTManager(settings=settings, initial_engine="whisper")
        # Simulate loaded whisper.cpp adapter
        mock_client = MagicMock()
        mock_client.aclose = AsyncMock()
        mgr._adapter._client = mock_client
        assert mgr.is_loaded

        mock_onnx_model = MagicMock()
        mock_onnx_model.recognize.return_value = " parakeet text "
        fake_onnx_asr = ModuleType("onnx_asr")
        fake_onnx_asr.load_model = MagicMock(return_value=mock_onnx_model)

        with patch.dict(sys.modules, {"onnx_asr": fake_onnx_asr}), \
             patch.object(mgr._adapter, "unload", wraps=mgr._adapter.unload) as mock_unload, \
             patch("app.services.stt_service.gc.collect") as mock_gc:
            switched, load_ms = await mgr.set_engine("parakeet")

        assert switched is True
        assert isinstance(load_ms, int)
        assert mgr.engine == "parakeet"
        assert isinstance(mgr._adapter, ParakeetAdapter)
        assert mgr.is_loaded
        mock_unload.assert_called_once()
        mock_gc.assert_called_once()
        fake_onnx_asr.load_model.assert_called_once_with(
            "nemo-parakeet-tdt-0.6b-v2",
            quantization="int8",
        )

        # No-op when already active and loaded
        switched_again, load_ms_again = await mgr.set_engine("parakeet")
        assert switched_again is False
        assert load_ms_again == 0

    @pytest.mark.asyncio
    async def test_set_engine_invalid_raises_value_error(self):
        settings = STTSettings(backend="whisper.cpp")
        mgr = STTManager(settings=settings, initial_engine="whisper")
        with pytest.raises(ValueError):
            await mgr.set_engine("invalid_engine")  # type: ignore[arg-type]

    @pytest.mark.asyncio
    async def test_transcribe_normalizes_and_routes_to_active_adapter(self):
        settings = STTSettings(backend="whisper.cpp")
        mgr = STTManager(settings=settings, initial_engine="parakeet")

        mock_onnx_model = MagicMock()
        mock_onnx_model.recognize.return_value = "  hello parakeet  "
        fake_onnx_asr = ModuleType("onnx_asr")
        fake_onnx_asr.load_model = MagicMock(return_value=mock_onnx_model)

        stereo_audio = np.ones((800, 2), dtype=np.float64) * 0.25

        with patch.dict(sys.modules, {"onnx_asr": fake_onnx_asr}):
            text = await mgr.transcribe(stereo_audio, sample_rate=16000)

        assert text == "hello parakeet"
        assert mgr.is_loaded
        mock_onnx_model.recognize.assert_called_once()
        passed_audio = mock_onnx_model.recognize.call_args[0][0]
        assert passed_audio.dtype == np.float32
        assert passed_audio.ndim == 1
        assert passed_audio.shape == (800,)
        assert mock_onnx_model.recognize.call_args[1]["sample_rate"] == 16000

    @pytest.mark.asyncio
    async def test_shutdown_unloads_and_collects_gc(self):
        settings = STTSettings(backend="faster-whisper")
        mgr = STTManager(settings=settings, initial_engine="whisper")
        mgr._adapter._model = MagicMock()
        assert mgr.is_loaded

        with patch("app.services.stt_service.gc.collect") as mock_gc:
            await mgr.shutdown()

        assert not mgr.is_loaded
        mock_gc.assert_called_once()

    @pytest.mark.asyncio
    async def test_shutdown_awaits_async_adapter_shutdown(self):
        settings = STTSettings(backend="whisper.cpp")
        mgr = STTManager(settings=settings, initial_engine="whisper")
        mock_client = MagicMock()
        mock_client.aclose = AsyncMock()
        mgr._adapter._client = mock_client
        assert mgr.is_loaded

        with patch("app.services.stt_service.gc.collect") as mock_gc:
            await mgr.shutdown()

        assert not mgr.is_loaded
        mock_client.aclose.assert_awaited_once()
        mock_gc.assert_called_once()

    @pytest.mark.asyncio
    async def test_set_engine_parakeet_to_whisper_unloads_and_reloads(self):
        settings = STTSettings(backend="whisper.cpp")
        mgr = STTManager(settings=settings, initial_engine="parakeet")
        mgr._adapter._model = MagicMock()
        assert mgr.is_loaded

        with patch.object(mgr._adapter, "unload", wraps=mgr._adapter.unload) as mock_unload, \
             patch("app.services.stt_service.gc.collect") as mock_gc, \
             patch.object(WhisperCppService, "initialize", autospec=True) as mock_init:
            mock_init.side_effect = lambda self: setattr(self, "_client", MagicMock())
            switched, load_ms = await mgr.set_engine("whisper")

        assert switched is True
        assert isinstance(load_ms, int)
        assert mgr.engine == "whisper"
        assert isinstance(mgr._adapter, WhisperCppService)
        assert mgr.is_loaded
        mock_unload.assert_called_once()
        mock_gc.assert_called_once()
        mock_init.assert_called_once()

    @pytest.mark.asyncio
    async def test_set_engine_rollback_reloads_previous_on_failure(self):
        settings = STTSettings(backend="whisper.cpp")
        mgr = STTManager(settings=settings, initial_engine="whisper")
        mock_client = MagicMock()
        mock_client.aclose = AsyncMock()
        mgr._adapter._client = mock_client
        assert mgr.is_loaded

        fake_onnx_asr = ModuleType("onnx_asr")
        fake_onnx_asr.load_model = MagicMock(side_effect=RuntimeError("onnx load boom"))

        with patch.dict(sys.modules, {"onnx_asr": fake_onnx_asr}), \
             patch.object(WhisperCppService, "initialize", autospec=True) as mock_init:
            mock_init.side_effect = lambda self: setattr(self, "_client", MagicMock())
            with pytest.raises(RuntimeError, match="onnx load boom"):
                await mgr.set_engine("parakeet")

        assert mgr.engine == "whisper"
        assert isinstance(mgr._adapter, WhisperCppService)
        assert mgr.is_loaded
        mock_init.assert_called_once()
