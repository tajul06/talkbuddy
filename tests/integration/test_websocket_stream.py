"""TalkBuddy — WebSocket streaming integration tests."""

import asyncio
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import json
import sqlite3
import threading
from typing import Any, Dict, List

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main as app_main
from app.api.v1 import memories, sessions
from app.core.config import settings
from app.core.constants import VAD_END, VAD_FRAME_SAMPLES, VAD_SILENCE, VAD_START
from app.services.session_service import session_service


class _StubVADService:
    def __init__(self, *args, **kwargs):
        self.is_loaded = True
        self.scripted_events: List[tuple] = []

    def initialize(self) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def reset_state(self) -> None:
        pass

    def process_frame(self, chunk: np.ndarray) -> float:
        return 0.9 if self.scripted_events else 0.0

    def detect_endpoint(self, prob: float, min_silence_duration_ms=None):
        if self.scripted_events:
            return self.scripted_events.pop(0)
        return (False, VAD_SILENCE)


class _StubSTTService:
    def __init__(self, *args, initial_engine: str = "whisper", **kwargs):
        self.is_loaded = True
        self.engine = initial_engine
        self.transcript = "Tell me a joke"

    async def initialize(self) -> int:
        return 0

    async def shutdown(self) -> None:
        pass

    async def transcribe(self, audio: np.ndarray) -> str:
        return self.transcript


class _StubLLMService:
    def __init__(self, *args, **kwargs):
        self.is_loaded = True
        self.calls: List[List[Dict[str, str]]] = []
        self.reply_tokens = ["Sure, ", "here is one."]
        self.summary_json = json.dumps({
            "topics": ["humor"],
            "decisions": [],
            "unresolved": [],
            "mood": "cheerful",
            "summary_text": "User asked for a joke.",
        })
        self.facts_json = json.dumps([
            {
                "fact_text": "User likes jokes",
                "category": "preference",
                "confidence": 0.9,
            }
        ])

    def initialize(self) -> None:
        pass

    async def shutdown(self) -> None:
        pass

    async def generate_stream(self, messages: List[Dict[str, str]], cancellation_token=None):
        self.calls.append(messages)
        prompt_text = messages[0].get("content", "") if messages else ""
        if "expert conversational summarizer" in prompt_text:
            yield self.summary_json
            return
        if "memory consolidation expert" in prompt_text:
            yield self.facts_json
            return
        for tok in self.reply_tokens:
            if cancellation_token and cancellation_token.is_cancelled():
                break
            yield tok


class _StubTTSService:
    def __init__(self, *args, **kwargs):
        self.is_loaded = True
        self.synthesize_calls: List[Dict[str, Any]] = []
        self.custom_synthesize = None

    def initialize(self) -> None:
        pass

    def shutdown(self) -> None:
        pass

    async def synthesize(self, text: str, **kwargs) -> np.ndarray:
        self.synthesize_calls.append({"text": text, **kwargs})
        if self.custom_synthesize is not None:
            return await self.custom_synthesize(text, **kwargs)
        return np.full(240, 0.1, dtype=np.float32)


@pytest.fixture
def ws_env(tmp_path, monkeypatch):
    """Create a TestClient with temporary SQLite DB and stubbed AI services."""
    db_path = tmp_path / "test_ws_talkbuddy.db"
    monkeypatch.setattr(settings.database, "path", str(db_path))

    monkeypatch.setattr(app_main, "VADService", _StubVADService)
    monkeypatch.setattr(app_main, "STTManager", _StubSTTService)
    monkeypatch.setattr(app_main, "LLMService", _StubLLMService)
    monkeypatch.setattr(app_main, "TTSService", _StubTTSService)

    session_service._sessions.clear()

    app = app_main.create_app()
    with TestClient(app) as test_client:
        yield {
            "client": test_client,
            "db_path": db_path,
            "vad": app_main.vad_service,
            "stt": app_main.stt_service,
            "llm": app_main.llm_service,
            "tts": app_main.tts_service,
            "db": app_main.db_service,
        }

    session_service._sessions.clear()
    session_service.db = None
    session_service.memory_service = None
    session_service.memory_worker = None
    memories.db_service = None
    if hasattr(sessions, "db_service"):
        sessions.db_service = None


def _receive_with_timeout(ws, timeout: float = 3.0):
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(ws.receive)
    try:
        return future.result(timeout=timeout)
    except FuturesTimeoutError as exc:
        raise TimeoutError(f"Timed out waiting for WebSocket message after {timeout}s") from exc
    finally:
        executor.shutdown(wait=False)


def _receive_until(ws, stop_predicate, max_messages: int = 30, timeout: float = 3.0):
    events = []
    for _ in range(max_messages):
        msg = _receive_with_timeout(ws, timeout=timeout)
        if msg.get("type") == "websocket.close":
            break
        if "text" in msg and msg["text"] is not None:
            item = json.loads(msg["text"])
        elif "bytes" in msg and msg["bytes"] is not None:
            item = {"type": "_binary", "bytes": msg["bytes"]}
        else:
            continue
        events.append(item)
        if stop_predicate(item):
            break
    return events


def test_ws_opening_text_speaks_first(ws_env):
    client: TestClient = ws_env["client"]
    tts: _StubTTSService = ws_env["tts"]

    with client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({
            "type": "init",
            "voice": "af_bella",
            "tts_speed": 1.15,
            "opening_text": "Hey there",
        })

        events = _receive_until(
            ws,
            lambda e: e.get("type") == "agent_state" and e.get("state") == "LISTENING",
        )

    types = [e["type"] for e in events]
    assert types == [
        "session",
        "agent_state",
        "llm_chunk",
        "_binary",
        "turn_end",
        "agent_state",
    ]
    assert events[0]["voice"] == "af_bella"
    assert events[1]["state"] == "SPEAKING"
    assert events[2]["token"] == "Hey there"
    assert len(events[3]["bytes"]) > 0
    assert events[5]["state"] == "LISTENING"

    assert len(tts.synthesize_calls) == 1
    assert tts.synthesize_calls[0]["text"] == "Hey there"
    assert tts.synthesize_calls[0]["voice"] == "af_bella"
    assert tts.synthesize_calls[0]["speed"] == 1.15


def test_ws_incognito_skips_sqlite(ws_env):
    client: TestClient = ws_env["client"]
    db_path = ws_env["db_path"]

    with client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({
            "type": "init",
            "incognito": True,
            "opening_text": "Private greeting",
        })
        _receive_until(
            ws,
            lambda e: e.get("type") == "agent_state" and e.get("state") == "LISTENING",
        )

    conn = sqlite3.connect(str(db_path))
    try:
        for table in ("sessions", "messages", "session_summaries", "long_term_memories"):
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            assert count == 0, f"Expected 0 rows in {table} for incognito, found {count}"
    finally:
        conn.close()


def test_ws_remember_details_false_saves_past_only(ws_env):
    client: TestClient = ws_env["client"]
    db = ws_env["db"]
    db_path = ws_env["db_path"]
    vad: _StubVADService = ws_env["vad"]
    llm: _StubLLMService = ws_env["llm"]

    # Seed an existing long-term memory fact that must NOT be injected when remember_details=False
    asyncio.run(
        db.add_fact(
            user_id="default_user",
            fact_text="User loves espresso",
            category="preference",
            confidence=0.95,
        )
    )

    vad.scripted_events = [
        (True, VAD_START),
        (True, VAD_END),
    ]
    pcm_frame = np.zeros(VAD_FRAME_SAMPLES, dtype=np.int16).tobytes()

    with client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({
            "type": "init",
            "user_id": "default_user",
            "remember_details": False,
            "incognito": False,
            "opening_text": "Welcome",
        })
        session_ev = _receive_until(ws, lambda e: e.get("type") == "session")[0]
        sess_id = session_ev["session_id"]

        # Finish opening_text turn
        _receive_until(
            ws,
            lambda e: e.get("type") == "agent_state" and e.get("state") == "LISTENING",
        )

        # Send two frames to trigger VAD_START -> VAD_END -> STT -> LLM -> TTS
        ws.send_bytes(pcm_frame)
        ws.send_bytes(pcm_frame)

        _receive_until(
            ws,
            lambda e: e.get("type") == "turn_end",
        )

    # Verify LLM prompt during the user turn did NOT contain long-term facts
    chat_calls = [
        c for c in llm.calls
        if c and "expert conversational summarizer" not in c[0].get("content", "")
        and "memory consolidation expert" not in c[0].get("content", "")
    ]
    assert len(chat_calls) == 1
    flattened_prompt = "\n".join(m["content"] for m in chat_calls[0])
    assert "User loves espresso" not in flattened_prompt

    conn = sqlite3.connect(str(db_path))
    try:
        sess_row = conn.execute(
            "SELECT status FROM sessions WHERE session_id = ?", (sess_id,)
        ).fetchone()
        assert sess_row is not None
        assert sess_row[0] == "ended"

        msg_rows = conn.execute(
            "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id ASC",
            (sess_id,),
        ).fetchall()
        assert len(msg_rows) >= 2
        assert any(r[0] == "user" and r[1] == "Tell me a joke" for r in msg_rows)
        assert any(r[0] == "assistant" for r in msg_rows)

        summary_count = conn.execute(
            "SELECT COUNT(*) FROM session_summaries WHERE session_id = ?",
            (sess_id,),
        ).fetchone()[0]
        assert summary_count == 1

        # Fact extraction must be skipped: only the 1 pre-seeded fact remains
        fact_count = conn.execute("SELECT COUNT(*) FROM long_term_memories").fetchone()[0]
        assert fact_count == 1
    finally:
        conn.close()


def test_ws_barge_in_during_opening_text(ws_env):
    client: TestClient = ws_env["client"]
    tts: _StubTTSService = ws_env["tts"]
    vad: _StubVADService = ws_env["vad"]
    db_path = ws_env["db_path"]

    second_started = threading.Event()
    release_state: Dict[str, Any] = {}

    async def slow_synthesize(text: str, **kwargs) -> np.ndarray:
        # Let sentence 1 enqueue audio, then pause on sentence 2 so interrupt drains queued audio
        if len(tts.synthesize_calls) == 2:
            release_state["loop"] = asyncio.get_running_loop()
            release_state["event"] = asyncio.Event()
            second_started.set()
            await release_state["event"].wait()
        return np.full(120, 0.1, dtype=np.float32)

    tts.custom_synthesize = slow_synthesize

    vad.scripted_events = [
        (True, VAD_START),
        (True, VAD_END),
    ]
    pcm_frame = np.zeros(VAD_FRAME_SAMPLES, dtype=np.int16).tobytes()

    with client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({
            "type": "init",
            "opening_text": "Welcome back to TalkBuddy! How can I help you today?",
        })
        session_ev = _receive_until(ws, lambda e: e.get("type") == "session")[0]
        sess_id = session_ev["session_id"]

        assert second_started.wait(timeout=3.0)
        ws.send_json({"type": "interrupt"})
        release_state["loop"].call_soon_threadsafe(release_state["event"].set)

        barge_events = _receive_until(
            ws,
            lambda e: e.get("type") == "agent_state" and e.get("state") == "LISTENING",
        )

        assert any(e.get("type") == "interrupted" for e in barge_events)
        assert not any(e.get("type") == "turn_end" for e in barge_events)
        assert barge_events[-1] == {"type": "agent_state", "state": "LISTENING"}

        # Interrupted greeting must NOT be recorded in session history
        active_session = session_service.get(sess_id)
        assert active_session is not None
        assert len(active_session.history) == 1  # Only system prompt

        # Subsequent turn must still complete turn_end -> LISTENING without concatenating interrupted text
        ws.send_bytes(pcm_frame)
        ws.send_bytes(pcm_frame)
        followup_events = _receive_until(
            ws,
            lambda e: e.get("type") == "agent_state" and e.get("state") == "LISTENING",
        )
        assert any(e.get("type") == "turn_end" for e in followup_events)
        assert followup_events[-1] == {"type": "agent_state", "state": "LISTENING"}

        assistant_msgs = [m.content for m in active_session.history if m.role == "assistant"]
        assert assistant_msgs == ["Sure, here is one."]

    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id ASC",
            (sess_id,),
        ).fetchall()
        assert rows == [
            ("user", "Tell me a joke"),
            ("assistant", "Sure, here is one."),
        ]
    finally:
        conn.close()


def test_ws_invalid_resume_session_id(ws_env):
    client: TestClient = ws_env["client"]
    db_path = ws_env["db_path"]

    with client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({
            "type": "init",
            "resume_from_session_id": "nonexistent-id",
        })
        session_msg = ws.receive_json()
        assert session_msg["type"] == "session"
        assert session_msg["session_id"]

        ws.send_json({"type": "ping"})
        assert ws.receive_json() == {"type": "pong"}

    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT session_id FROM sessions WHERE session_id = ?",
            (session_msg["session_id"],),
        ).fetchone()
        assert row is not None
    finally:
        conn.close()


def test_ws_valid_resume_session_id_injects_context(ws_env):
    client: TestClient = ws_env["client"]
    db = ws_env["db"]
    vad: _StubVADService = ws_env["vad"]
    llm: _StubLLMService = ws_env["llm"]

    async def _seed_past():
        await db.create_session(
            session_id="old-sess-1",
            user_id="default_user",
            persona_id="maya",
            persona_name="Maya",
        )
        await db.add_message("old-sess-1", "user", "My dog is named Biscuit.")
        await db.add_message("old-sess-1", "assistant", "Biscuit is a great name!")
        await db.end_session("old-sess-1")
        await db.add_session_summary(
            session_id="old-sess-1",
            user_id="default_user",
            topics=["pets"],
            decisions=[],
            unresolved=[],
            mood="happy",
            summary_text="Talked about the user's dog Biscuit.",
        )

    asyncio.run(_seed_past())

    vad.scripted_events = [
        (True, VAD_START),
        (True, VAD_END),
    ]
    pcm_frame = np.zeros(VAD_FRAME_SAMPLES, dtype=np.int16).tobytes()

    with client.websocket_connect("/api/v1/voice/stream") as ws:
        ws.send_json({
            "type": "init",
            "user_id": "default_user",
            "persona_id": "maya",
            "persona_name": "Maya",
            "resume_from_session_id": "old-sess-1",
        })
        session_msg = ws.receive_json()
        assert session_msg["type"] == "session"

        ws.send_bytes(pcm_frame)
        ws.send_bytes(pcm_frame)
        _receive_until(ws, lambda e: e.get("type") == "turn_end")

    chat_calls = [
        c for c in llm.calls
        if c and "expert conversational summarizer" not in c[0].get("content", "")
        and "memory consolidation expert" not in c[0].get("content", "")
    ]
    assert len(chat_calls) == 1
    flattened_prompt = "\n".join(m["content"] for m in chat_calls[0])
    assert "Talked about the user's dog Biscuit." in flattened_prompt
    assert "My dog is named Biscuit." in flattened_prompt
