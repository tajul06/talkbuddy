"""TalkBuddy — REST endpoints integration tests."""

import asyncio
import pytest
from fastapi.testclient import TestClient

from app import main as app_main
from app.api.v1 import memories, sessions
from app.core.config import settings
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


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Create a TestClient backed by a temporary SQLite database and stubbed AI models."""
    db_path = tmp_path / "test_talkbuddy.db"
    monkeypatch.setattr(settings.database, "path", str(db_path))

    monkeypatch.setattr(app_main, "VADService", _StubSyncService)
    monkeypatch.setattr(app_main, "STTService", _StubSyncService)
    monkeypatch.setattr(app_main, "WhisperCppService", _StubSyncService)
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


def test_memory_facts_empty_db_returns_200(client: TestClient):
    response = client.get("/api/v1/memory/facts")
    assert response.status_code == 200
    assert response.json() == []


def test_memory_facts_crud_round_trip(client: TestClient):
    create_resp = client.post(
        "/api/v1/memory/facts",
        json={
            "user_id": "default_user",
            "fact_text": "Drinks espresso every morning",
            "category": "preference",
            "confidence": 0.9,
        },
    )
    assert create_resp.status_code == 200
    created = create_resp.json()
    fact_id = created["id"]
    assert isinstance(fact_id, int)
    assert created["fact_text"] == "Drinks espresso every morning"
    assert created["category"] == "preference"

    list_resp = client.get("/api/v1/memory/facts")
    assert list_resp.status_code == 200
    facts = list_resp.json()
    assert len(facts) == 1
    assert facts[0]["id"] == fact_id

    update_resp = client.put(
        f"/api/v1/memory/facts/{fact_id}",
        json={"fact_text": "Drinks oat milk latte", "confidence": 0.95},
    )
    assert update_resp.status_code == 200
    updated = update_resp.json()
    assert updated["fact_text"] == "Drinks oat milk latte"
    assert updated["confidence"] == pytest.approx(0.95)

    delete_resp = client.delete(f"/api/v1/memory/facts/{fact_id}")
    assert delete_resp.status_code == 200
    assert delete_resp.json() == {"status": "deleted", "fact_id": fact_id}

    after_resp = client.get("/api/v1/memory/facts")
    assert after_resp.status_code == 200
    assert after_resp.json() == []


def test_sessions_history_fallback_and_clear(client: TestClient):
    db = memories.db_service
    assert db is not None and db.is_connected

    async def _seed():
        await db.create_session(
            session_id="past-sess-1",
            user_id="default_user",
            persona_id="maya",
            persona_name="Maya",
        )
        await db.add_message("past-sess-1", "user", "Hey Maya, long day today.")
        await db.add_message("past-sess-1", "assistant", "Take a breath. Want to talk about it?")
        await db.end_session("past-sess-1")
        await db.add_session_summary(
            session_id="past-sess-1",
            user_id="default_user",
            topics={"primary": ["work", "relaxation"]},
            decisions={"next": ["stretch"]},
            unresolved={},
            mood="tired",
            summary_text="Decompressed after a long workday.",
        )

    asyncio.run(_seed())

    history_resp = client.get("/api/v1/sessions/history?user_id=default_user&limit=50")
    assert history_resp.status_code == 200
    history = history_resp.json()
    assert len(history) == 1
    item = history[0]
    assert item["session_id"] == "past-sess-1"
    assert item["persona_id"] == "maya"
    assert item["persona_name"] == "Maya"
    assert item["summary_text"] == "Decompressed after a long workday."
    assert item["duration_seconds"] >= 0.0
    assert item["topics"] == {"primary": ["work", "relaxation"]}
    assert len(item["transcript"]) == 2
    assert item["transcript"][0]["role"] == "user"
    assert item["transcript"][0]["content"] == "Hey Maya, long day today."
    assert item["transcript"][1]["role"] == "assistant"

    # Active memory does not contain past-sess-1; GET /sessions/{id} should fall back to SQLite
    detail_resp = client.get("/api/v1/sessions/past-sess-1")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["session_id"] == "past-sess-1"
    assert len(detail["history"]) == 2
    assert detail["history"][0]["content"] == "Hey Maya, long day today."

    clear_resp = client.delete("/api/v1/sessions/history?user_id=default_user")
    assert clear_resp.status_code == 200
    assert clear_resp.json() == {"status": "cleared", "user_id": "default_user"}

    after_clear = client.get("/api/v1/sessions/history?user_id=default_user")
    assert after_clear.status_code == 200
    assert after_clear.json() == []


def test_delete_session_removes_persisted_record(client: TestClient):
    db = memories.db_service
    assert db is not None and db.is_connected

    async def _seed():
        await db.create_session(
            session_id="past-sess-2",
            user_id="default_user",
            persona_id="miles",
            persona_name="Miles",
        )
        await db.add_message("past-sess-2", "user", "Quick hello")
        await db.end_session("past-sess-2")

    asyncio.run(_seed())

    del_resp = client.delete("/api/v1/sessions/past-sess-2")
    assert del_resp.status_code == 200
    assert del_resp.json() == {"session_id": "past-sess-2", "status": "deleted"}

    assert client.get("/api/v1/sessions/past-sess-2").status_code == 404
    assert client.get("/api/v1/sessions/history?user_id=default_user").json() == []
