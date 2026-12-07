"""TalkBuddy — Integration tests for experiments settings, LLM proxy, and prompt CRUD endpoints."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from app import main as app_main
from app.api.v1 import memories, sessions
from app.core.config import LLMSettings, settings
from app.core.prompts import PERSONA_PROMPTS
from app.pipeline.interruption import CancellationToken
from app.services.llm_service import LLMService
from app.services.session_service import session_service


class _StubSyncService:
    def __init__(self, *args, **kwargs):
        self.is_loaded = True

    def initialize(self) -> None:
        pass

    def shutdown(self) -> None:
        pass


class _StubLLMService:
    def __init__(self, *args, **kwargs):
        self.is_loaded = True

    def initialize(self) -> None:
        pass

    async def shutdown(self) -> None:
        pass


class _StubSTTManager:
    def __init__(self, *args, initial_engine: str = "whisper", **kwargs):
        self.is_loaded = True
        self.engine = initial_engine
        self.set_engine = AsyncMock(return_value=(True, 42))

    async def initialize(self) -> int:
        return 10

    async def shutdown(self) -> None:
        pass


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Create a TestClient backed by a temporary SQLite database and stubbed AI models."""
    db_path = tmp_path / "test_experiments.db"
    monkeypatch.setattr(settings.database, "path", str(db_path))

    monkeypatch.setattr(app_main, "VADService", _StubSyncService)
    monkeypatch.setattr(app_main, "STTService", _StubSyncService)
    monkeypatch.setattr(app_main, "WhisperCppService", _StubSyncService)
    monkeypatch.setattr(app_main, "STTManager", _StubSTTManager)
    monkeypatch.setattr(app_main, "LLMService", _StubLLMService)
    monkeypatch.setattr(app_main, "TTSService", _StubSyncService)

    session_service._sessions.clear()

    app = app_main.create_app()
    with TestClient(app) as test_client:
        yield test_client

    session_service._sessions.clear()
    session_service.db = None
    memories.db_service = None
    if hasattr(sessions, "db_service"):
        sessions.db_service = None


def test_prompts_get_unknown_persona_returns_404(client: TestClient):
    resp = client.get("/api/prompts/unknown_persona")
    assert resp.status_code == 404


def test_prompts_crud_round_trip(client: TestClient):
    # Initial GET returns defaults and no override
    resp = client.get("/api/prompts/maya")
    assert resp.status_code == 200
    data = resp.json()
    assert data["default_prompt"] == PERSONA_PROMPTS["maya"]["default"]
    assert data["nsfw_default_prompt"] == PERSONA_PROMPTS["maya"]["nsfw"]
    assert data["custom_nsfw_override"] is None
    assert data["active_nsfw_prompt"] == PERSONA_PROMPTS["maya"]["nsfw"]

    # PUT custom override
    custom_text = "Custom adult prompt for Maya."
    put_resp = client.put("/api/prompts/maya/nsfw", json={"prompt": custom_text})
    assert put_resp.status_code == 200
    put_data = put_resp.json()
    assert put_data["custom_nsfw_override"] == custom_text
    assert put_data["active_nsfw_prompt"] == custom_text

    # GET reflects persisted override
    get_after_put = client.get("/api/prompts/maya")
    assert get_after_put.status_code == 200
    assert get_after_put.json()["custom_nsfw_override"] == custom_text
    assert get_after_put.json()["active_nsfw_prompt"] == custom_text

    # DELETE removes override
    del_resp = client.delete("/api/prompts/maya/nsfw")
    assert del_resp.status_code == 200
    del_data = del_resp.json()
    assert del_data["custom_nsfw_override"] is None
    assert del_data["active_nsfw_prompt"] == PERSONA_PROMPTS["maya"]["nsfw"]


def test_prompts_put_delete_unknown_persona_returns_404(client: TestClient):
    assert client.put("/api/prompts/nonexistent/nsfw", json={"prompt": "x"}).status_code == 404
    assert client.delete("/api/prompts/nonexistent/nsfw").status_code == 404


def test_settings_experiments_get_and_put(client: TestClient):
    get_resp = client.get("/api/settings/experiments")
    assert get_resp.status_code == 200
    initial = get_resp.json()
    assert initial["base_url"] == ""
    assert initial["nsfw_enabled"] is False
    assert initial["ephemeral_no_history"] is True
    assert initial["stt_engine"] == "whisper"

    put_resp = client.put(
        "/api/settings/experiments",
        json={
            "base_url": "http://127.0.0.1:1234",
            "model": "llama-3.1-8b",
            "nsfw_enabled": True,
        },
    )
    assert put_resp.status_code == 200
    updated = put_resp.json()
    assert updated["base_url"] == "http://127.0.0.1:1234/v1"
    assert updated["model"] == "llama-3.1-8b"
    assert updated["nsfw_enabled"] is True

    get_again = client.get("/api/settings/experiments")
    assert get_again.status_code == 200
    assert get_again.json() == updated


def test_llm_models_success_and_failure(client: TestClient, monkeypatch):
    from app.api import experiments as experiments_api

    mock_client = MagicMock()
    mock_client.models.list = AsyncMock(
        return_value=SimpleNamespace(
            data=[SimpleNamespace(id="model-a"), SimpleNamespace(id="model-b")]
        )
    )
    mock_client.close = AsyncMock()
    mock_ctor = MagicMock(return_value=mock_client)
    monkeypatch.setattr(experiments_api, "AsyncOpenAI", mock_ctor)

    resp = client.post(
        "/api/llm/models",
        json={"base_url": "http://localhost:11434", "api_key": ""},
    )
    assert resp.status_code == 200
    assert resp.json() == {"models": ["model-a", "model-b"]}
    mock_ctor.assert_called_once_with(
        base_url="http://localhost:11434/v1",
        api_key="local",
        timeout=10.0,
    )
    mock_client.close.assert_awaited_once()

    # Failure raises 502
    failing_client = MagicMock()
    failing_client.models.list = AsyncMock(side_effect=RuntimeError("connection refused"))
    failing_client.close = AsyncMock()
    monkeypatch.setattr(experiments_api, "AsyncOpenAI", MagicMock(return_value=failing_client))

    fail_resp = client.post(
        "/api/llm/models",
        json={"base_url": "http://localhost:11434"},
    )
    assert fail_resp.status_code == 502
    assert "connection refused" in fail_resp.json()["detail"]
    failing_client.close.assert_awaited_once()


def test_llm_test_success_and_failure(client: TestClient, monkeypatch):
    from app.api import experiments as experiments_api

    async def _fake_stream():
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hi"))])

    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=_fake_stream())
    mock_client.close = AsyncMock()
    mock_ctor = MagicMock(return_value=mock_client)
    monkeypatch.setattr(experiments_api, "AsyncOpenAI", mock_ctor)

    resp = client.post(
        "/api/llm/test",
        json={"base_url": "http://localhost:8080", "api_key": "sk-test", "model": "my-model"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert isinstance(body["ttft_ms"], int)
    assert body["ttft_ms"] >= 0
    assert body["error"] is None
    mock_ctor.assert_called_once_with(
        base_url="http://localhost:8080/v1",
        api_key="sk-test",
        timeout=10.0,
    )
    mock_client.close.assert_awaited_once()

    # Failure returns ok=False
    failing_client = MagicMock()
    failing_client.chat.completions.create = AsyncMock(side_effect=RuntimeError("timeout"))
    failing_client.close = AsyncMock()
    monkeypatch.setattr(experiments_api, "AsyncOpenAI", MagicMock(return_value=failing_client))

    fail_resp = client.post(
        "/api/llm/test",
        json={"base_url": "http://localhost:8080"},
    )
    assert fail_resp.status_code == 200
    fail_body = fail_resp.json()
    assert fail_body["ok"] is False
    assert fail_body["ttft_ms"] is None
    assert "timeout" in fail_body["error"]
    failing_client.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_llm_service_dynamic_openai_stream_and_cancellation(monkeypatch):
    from app.services import llm_service as llm_module

    async def _fake_stream():
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))])
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world"))])
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="!"))])

    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=_fake_stream())
    mock_client.close = AsyncMock()
    mock_ctor = MagicMock(return_value=mock_client)
    monkeypatch.setattr(llm_module, "AsyncOpenAI", mock_ctor)

    service = LLMService(LLMSettings(api_url="http://127.0.0.1:8080"))
    result = await service.generate(
        messages=[{"role": "user", "content": "hi"}],
        base_url="http://127.0.0.1:1234",
        api_key="secret",
        model="custom-model",
    )
    assert result == "Hello world!"
    mock_ctor.assert_called_once_with(
        base_url="http://127.0.0.1:1234/v1",
        api_key="secret",
        timeout=120.0,
    )
    mock_client.close.assert_awaited_once()

    # Cancellation stops streaming mid-way
    async def _fake_stream_cancel():
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="First"))])
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Second"))])

    mock_client.chat.completions.create = AsyncMock(return_value=_fake_stream_cancel())
    mock_client.close.reset_mock()
    token = CancellationToken()
    collected = []
    async for chunk in service.generate_stream(
        messages=[{"role": "user", "content": "hi"}],
        cancellation_token=token,
        model="custom-model",
    ):
        collected.append(chunk)
        token.cancel()

    assert collected == ["First"]
    mock_client.close.assert_awaited_once()


def test_settings_experiments_validation_rejects_invalid_types(client: TestClient):
    resp_num = client.put("/api/settings/experiments", json={"base_url": 123})
    assert resp_num.status_code == 422

    resp_bool = client.put("/api/settings/experiments", json={"nsfw_enabled": "false"})
    assert resp_bool.status_code == 422


def test_prompts_put_blank_prompt_returns_422(client: TestClient):
    resp_empty = client.put("/api/prompts/maya/nsfw", json={"prompt": ""})
    assert resp_empty.status_code == 422

    resp_ws = client.put("/api/prompts/maya/nsfw", json={"prompt": "   \n\t  "})
    assert resp_ws.status_code == 422


def test_put_experiments_stt_switches_engine_and_persists(client: TestClient):
    from app.api import experiments as experiments_api

    resp = client.put("/api/experiments/stt", json={"engine": "parakeet"})
    assert resp.status_code == 200
    assert resp.json() == {"engine": "parakeet", "switched": True, "load_ms": 42}
    experiments_api.stt_service.set_engine.assert_awaited_once_with("parakeet")

    settings_resp = client.get("/api/settings/experiments")
    assert settings_resp.status_code == 200
    assert settings_resp.json()["stt_engine"] == "parakeet"


def test_put_experiments_stt_invalid_engine_returns_422(client: TestClient):
    resp = client.put("/api/experiments/stt", json={"engine": "invalid"})
    assert resp.status_code == 422


def test_put_experiments_stt_failure_returns_502_without_persisting(client: TestClient):
    from app.api import experiments as experiments_api

    experiments_api.stt_service.set_engine = AsyncMock(
        side_effect=RuntimeError("parakeet load failed")
    )

    resp = client.put("/api/experiments/stt", json={"engine": "parakeet"})
    assert resp.status_code == 502
    assert "parakeet load failed" in resp.json()["detail"]

    settings_resp = client.get("/api/settings/experiments")
    assert settings_resp.status_code == 200
    assert settings_resp.json()["stt_engine"] == "whisper"
