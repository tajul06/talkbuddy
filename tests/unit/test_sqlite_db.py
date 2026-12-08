"""
Unit tests for local SQLiteService and DatabaseSettings.
"""

import pytest

from app.core.config import DatabaseSettings
from app.services.db_service import SQLiteService, SupabaseService


@pytest.mark.asyncio
async def test_sqlite_auto_creates_dir_and_empty_queries(tmp_path):
    db_path = tmp_path / "nested" / "talkbuddy.db"
    db = SQLiteService(DatabaseSettings(path=str(db_path)))
    db.initialize()

    try:
        assert db_path.parent.exists()
        assert db_path.exists()
        assert db.is_connected is True
        assert SupabaseService is SQLiteService
        assert await db.get_user_facts("default_user") == []
        assert await db.list_past_sessions("default_user") == []
    finally:
        db.close()
        assert db.is_connected is False


@pytest.mark.asyncio
async def test_facts_crud(tmp_path):
    db = SQLiteService(DatabaseSettings(path=str(tmp_path / "facts.db")))
    db.initialize()

    try:
        await db.ensure_user("default_user")

        fact_id_1 = await db.add_fact(
            user_id="default_user",
            fact_text="Prefers morning coffee",
            category="preference",
            confidence=0.9,
        )
        fact_id_2 = await db.add_fact(
            user_id="default_user",
            fact_text="Learning Japanese",
            category="goal",
            confidence=0.85,
        )
        assert isinstance(fact_id_1, int)
        assert isinstance(fact_id_2, int)

        all_facts = await db.get_user_facts("default_user")
        assert len(all_facts) == 2

        pref_facts = await db.get_user_facts("default_user", category="preference")
        assert len(pref_facts) == 1
        assert pref_facts[0]["id"] == fact_id_1
        assert pref_facts[0]["fact_text"] == "Prefers morning coffee"

        await db.update_fact(fact_id_1, "Prefers oat milk latte", 0.95)
        updated = await db.get_user_facts("default_user", category="preference")
        assert len(updated) == 1
        assert updated[0]["fact_text"] == "Prefers oat milk latte"
        assert updated[0]["confidence"] == pytest.approx(0.95)

        await db.delete_fact(fact_id_1)
        remaining = await db.get_user_facts("default_user")
        assert len(remaining) == 1
        assert remaining[0]["id"] == fact_id_2

        await db.delete_all_user_facts("default_user")
        assert await db.get_user_facts("default_user") == []
    finally:
        db.close()


@pytest.mark.asyncio
async def test_sessions_transcript_and_summary_history(tmp_path):
    db = SQLiteService(DatabaseSettings(path=str(tmp_path / "history.db")))
    db.initialize()

    try:
        await db.create_session(
            session_id="sess-1",
            user_id="default_user",
            persona_id="maya",
            persona_name="Maya",
        )
        await db.add_message("sess-1", "user", "Hey Maya, I need help winding down.")
        await db.add_message("sess-1", "assistant", "Of course. How was your day?")
        await db.update_session_activity("sess-1")
        await db.end_session("sess-1")

        recent_msgs = await db.get_recent_messages("sess-1", limit=10)
        assert recent_msgs == [
            {"role": "user", "content": "Hey Maya, I need help winding down."},
            {"role": "assistant", "content": "Of course. How was your day?"},
        ]

        await db.add_session_summary(
            session_id="sess-1",
            user_id="default_user",
            topics={"primary": ["evening reflection", "stress"]},
            decisions={"action": ["take a short walk"]},
            unresolved={"open": ["sleep schedule"]},
            mood="calm",
            summary_text="Talked about winding down after a busy day.",
        )

        summaries = await db.get_recent_summaries("default_user", limit=3)
        assert len(summaries) == 1
        assert summaries[0]["topics"] == {"primary": ["evening reflection", "stress"]}

        past_sessions = await db.list_past_sessions("default_user")
        assert len(past_sessions) == 1
        session_item = past_sessions[0]
        assert session_item["session_id"] == "sess-1"
        assert session_item["persona_id"] == "maya"
        assert session_item["persona_name"] == "Maya"
        assert session_item["summary_text"] == "Talked about winding down after a busy day."
        assert session_item["topics"] == {"primary": ["evening reflection", "stress"]}
        assert isinstance(session_item["duration_seconds"], float)
        assert session_item["duration_seconds"] >= 0.0
        assert session_item["message_count"] == 2

        transcript = await db.get_session_transcript("sess-1")
        assert transcript is not None
        assert transcript["session_id"] == "sess-1"
        assert transcript["persona_name"] == "Maya"
        assert len(transcript["messages"]) == 2
        assert transcript["messages"][0]["role"] == "user"
        assert transcript["messages"][1]["role"] == "assistant"

        # Add a second session to verify delete_session_record and clear_user_history
        await db.create_session("sess-2", user_id="default_user", persona_id="miles", persona_name="Miles")
        await db.add_message("sess-2", "user", "Quick check-in")
        assert await db.delete_session_record("sess-2") is True
        assert await db.delete_session_record("nonexistent") is False
        assert await db.get_session_transcript("sess-2") is None

        # Long-term facts should survive clear_user_history
        await db.add_fact("default_user", "Likes herbal tea", "preference", 0.8, source_session_id="sess-1")
        await db.clear_user_history("default_user")
        assert await db.list_past_sessions("default_user") == []
        assert await db.get_recent_summaries("default_user") == []
        assert await db.get_session_transcript("sess-1") is None
        facts = await db.get_user_facts("default_user")
        assert len(facts) == 1
        assert facts[0]["fact_text"] == "Likes herbal tea"
    finally:
        db.close()
