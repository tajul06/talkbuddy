"""
Unit tests for SQLiteService settings table, experiments persistence, and prompt overrides.
"""

import pytest

from app.core.config import DatabaseSettings
from app.services.db_service import DEFAULT_EXPERIMENTS_SETTINGS, SQLiteService


@pytest.mark.asyncio
async def test_settings_crud(tmp_path):
    db = SQLiteService(DatabaseSettings(path=str(tmp_path / "settings.db")))
    db.initialize()

    try:
        assert await db.get_setting("missing_key") is None

        await db.set_setting("theme", "dark")
        assert await db.get_setting("theme") == "dark"

        # Upsert overwrites existing value
        await db.set_setting("theme", "midnight")
        assert await db.get_setting("theme") == "midnight"

        await db.delete_setting("theme")
        assert await db.get_setting("theme") is None

        # Deleting a non-existent key is a safe no-op
        await db.delete_setting("theme")
        assert await db.get_setting("theme") is None
    finally:
        db.close()


@pytest.mark.asyncio
async def test_get_experiments_settings_returns_defaults_initially(tmp_path):
    db = SQLiteService(DatabaseSettings(path=str(tmp_path / "exp_defaults.db")))
    db.initialize()

    try:
        settings = await db.get_experiments_settings()
        assert settings == DEFAULT_EXPERIMENTS_SETTINGS
        assert settings == {
            "base_url": "",
            "api_key": "",
            "model": "",
            "nsfw_enabled": False,
            "nsfw_confirmed": False,
            "nsfw_model_override": "",
            "ephemeral_no_history": True,
            "pause_memory_writes": True,
            "stt_engine": "whisper",
        }
        # Mutating returned dict should not mutate DEFAULT_EXPERIMENTS_SETTINGS
        settings["model"] = "mutated"
        assert DEFAULT_EXPERIMENTS_SETTINGS["model"] == ""
    finally:
        db.close()


@pytest.mark.asyncio
async def test_save_experiments_settings_roundtrip_and_url_normalization(tmp_path):
    db = SQLiteService(DatabaseSettings(path=str(tmp_path / "exp_roundtrip.db")))
    db.initialize()

    try:
        saved = await db.save_experiments_settings(
            {
                "base_url": "https://api.example.com/",
                "api_key": "sk-test-123",
                "model": "gpt-4o-mini",
                "nsfw_enabled": True,
                "nsfw_confirmed": True,
                "nsfw_model_override": "custom-model",
                "ephemeral_no_history": False,
                "pause_memory_writes": False,
                "unknown_extra_field": "should_be_ignored",
            }
        )

        assert saved == {
            "base_url": "https://api.example.com/v1",
            "api_key": "sk-test-123",
            "model": "gpt-4o-mini",
            "nsfw_enabled": True,
            "nsfw_confirmed": True,
            "nsfw_model_override": "custom-model",
            "ephemeral_no_history": False,
            "pause_memory_writes": False,
            "stt_engine": "whisper",
        }
        assert "unknown_extra_field" not in saved

        loaded = await db.get_experiments_settings()
        assert loaded == saved

        # Partial update preserves existing fields and normalizes /v1 trailing slash
        updated = await db.save_experiments_settings(
            {
                "base_url": "http://localhost:11434/v1/",
                "model": "llama3",
            }
        )
        assert updated["base_url"] == "http://localhost:11434/v1"
        assert updated["model"] == "llama3"
        assert updated["api_key"] == "sk-test-123"
        assert updated["nsfw_enabled"] is True

        # Empty base_url normalizes to empty string
        cleared = await db.save_experiments_settings({"base_url": "   "})
        assert cleared["base_url"] == ""
    finally:
        db.close()


@pytest.mark.asyncio
async def test_get_experiments_settings_handles_corrupt_json(tmp_path):
    db = SQLiteService(DatabaseSettings(path=str(tmp_path / "exp_corrupt.db")))
    db.initialize()

    try:
        await db.set_setting("experiments", "not-valid-json{")
        settings = await db.get_experiments_settings()
        assert settings == DEFAULT_EXPERIMENTS_SETTINGS
    finally:
        db.close()


@pytest.mark.asyncio
async def test_nsfw_prompt_override_crud(tmp_path):
    db = SQLiteService(DatabaseSettings(path=str(tmp_path / "overrides.db")))
    db.initialize()

    try:
        assert await db.get_nsfw_prompt_override("maya") is None

        returned = await db.save_nsfw_prompt_override("maya", "Custom Maya override")
        assert returned == "Custom Maya override"
        assert await db.get_nsfw_prompt_override("maya") == "Custom Maya override"
        assert await db.get_setting("nsfw_prompt_maya") == "Custom Maya override"

        # Separate persona isolation
        assert await db.get_nsfw_prompt_override("miles") is None
        await db.save_nsfw_prompt_override("miles", "Custom Miles override")
        assert await db.get_nsfw_prompt_override("miles") == "Custom Miles override"

        await db.delete_nsfw_prompt_override("maya")
        assert await db.get_nsfw_prompt_override("maya") is None
        assert await db.get_nsfw_prompt_override("miles") == "Custom Miles override"
    finally:
        db.close()


@pytest.mark.asyncio
async def test_settings_methods_when_disconnected(tmp_path):
    db = SQLiteService(DatabaseSettings(path=str(tmp_path / "uninit.db")))
    assert await db.get_setting("k") is None
    await db.set_setting("k", "v")
    await db.delete_setting("k")
    assert await db.get_experiments_settings() == DEFAULT_EXPERIMENTS_SETTINGS
    assert await db.save_experiments_settings({"model": "x"}) == {
        **DEFAULT_EXPERIMENTS_SETTINGS,
        "model": "x",
    }
    assert await db.get_nsfw_prompt_override("maya") is None
    assert await db.save_nsfw_prompt_override("maya", "p") == "p"
    await db.delete_nsfw_prompt_override("maya")
