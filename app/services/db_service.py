"""
TalkBuddy — Local SQLite database service for offline memory and session persistence.
"""

import asyncio
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypeVar

from app.core.config import DatabaseSettings
from app.core.logging import get_logger
from app.core.prompts import normalize_openai_base_url

logger = get_logger()
T = TypeVar("T")

DEFAULT_EXPERIMENTS_SETTINGS: Dict[str, Any] = {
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


def _to_json(value: Any) -> str:
    """Serialize a Python object (or pass through a valid JSON string) for TEXT columns."""
    if value is None:
        return "{}"
    if isinstance(value, str):
        try:
            json.loads(value)
            return value
        except (json.JSONDecodeError, TypeError):
            return json.dumps(value)
    return json.dumps(value)


def _from_json(value: Optional[str]) -> Any:
    """Deserialize a JSON TEXT column into Python objects, defaulting to {}."""
    if value is None:
        return {}
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return {}


def _compute_duration(created_at: Optional[float], last_activity: Optional[float], ended_at: Optional[float]) -> float:
    """Compute session duration in seconds from timestamps."""
    if created_at is None:
        return 0.0
    end_ts = ended_at if ended_at is not None else last_activity
    if end_ts is None:
        return 0.0
    return max(0.0, float(end_ts) - float(created_at))


class SQLiteService:
    """Manages local SQLite connection and queries for TalkBuddy."""

    def __init__(self, settings: Optional[Any] = None):
        if isinstance(settings, DatabaseSettings):
            self.settings = settings
        elif settings is not None and hasattr(settings, "database") and isinstance(settings.database, DatabaseSettings):
            self.settings = settings.database
        else:
            self.settings = DatabaseSettings()
        self._conn: Optional[sqlite3.Connection] = None
        self._lock = threading.Lock()

    def initialize(self) -> None:
        """Open the SQLite database, configure pragmas, and create schema tables."""
        db_path = self.settings.path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        with self._lock:
            if self._conn is not None:
                return
            conn = sqlite3.connect(db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    persona_id TEXT,
                    persona_name TEXT,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at REAL NOT NULL,
                    last_activity REAL NOT NULL,
                    ended_at REAL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS long_term_memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    fact_text TEXT NOT NULL,
                    category TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 0.5,
                    source_session_id TEXT REFERENCES sessions(session_id) ON DELETE SET NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS session_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT UNIQUE NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                    topics TEXT,
                    decisions TEXT,
                    unresolved TEXT,
                    mood TEXT,
                    summary_text TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, timestamp, id);
                CREATE INDEX IF NOT EXISTS idx_summaries_user ON session_summaries(user_id, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_long_term_memories_user ON long_term_memories(user_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id, created_at DESC);
                """
            )
            conn.commit()
            self._conn = conn
            logger.info(f"SQLite database initialized at {db_path}")

    @property
    def is_connected(self) -> bool:
        return self._conn is not None

    def close(self) -> None:
        """Close the SQLite database connection."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    async def _run(self, fn: Callable[[sqlite3.Connection], T]) -> T:
        """Execute a synchronous DB function in a worker thread under the connection lock."""
        def _locked() -> T:
            with self._lock:
                if self._conn is None:
                    raise RuntimeError("SQLite database is not initialized")
                return fn(self._conn)

        return await asyncio.to_thread(_locked)

    @staticmethod
    def _ensure_user_sync(conn: sqlite3.Connection, user_id: str) -> None:
        conn.execute(
            "INSERT OR IGNORE INTO users (user_id, created_at) VALUES (?, ?)",
            (user_id, time.time()),
        )

    async def ensure_user(self, user_id: str) -> None:
        """Ensure a user exists in the database."""
        if not self.is_connected:
            return
        try:
            def _op(conn: sqlite3.Connection) -> None:
                self._ensure_user_sync(conn, user_id)
                conn.commit()

            await self._run(_op)
        except Exception as e:
            logger.error(f"Error ensuring user {user_id}: {e}")

    async def create_session(
        self,
        session_id: str,
        user_id: str = "default_user",
        persona_id: Optional[str] = None,
        persona_name: Optional[str] = None,
    ) -> None:
        """Create or reactivate a session record."""
        if not self.is_connected:
            return
        try:
            def _op(conn: sqlite3.Connection) -> None:
                now = time.time()
                self._ensure_user_sync(conn, user_id)
                conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, user_id, persona_id, persona_name, status, created_at, last_activity
                    )
                    VALUES (?, ?, ?, ?, 'active', ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        user_id = excluded.user_id,
                        persona_id = COALESCE(excluded.persona_id, sessions.persona_id),
                        persona_name = COALESCE(excluded.persona_name, sessions.persona_name),
                        status = 'active',
                        last_activity = excluded.last_activity
                    """,
                    (session_id, user_id, persona_id, persona_name, now, now),
                )
                conn.commit()

            await self._run(_op)
        except Exception as e:
            logger.error(f"Error creating session {session_id}: {e}")

    async def update_session_activity(self, session_id: str) -> None:
        """Update last activity timestamp."""
        if not self.is_connected:
            return
        try:
            def _op(conn: sqlite3.Connection) -> None:
                conn.execute(
                    "UPDATE sessions SET last_activity = ? WHERE session_id = ?",
                    (time.time(), session_id),
                )
                conn.commit()

            await self._run(_op)
        except Exception as e:
            logger.error(f"Error updating session activity for {session_id}: {e}")

    async def end_session(self, session_id: str) -> None:
        """Mark session as ended."""
        if not self.is_connected:
            return
        try:
            def _op(conn: sqlite3.Connection) -> None:
                now = time.time()
                conn.execute(
                    "UPDATE sessions SET status = 'ended', ended_at = ?, last_activity = ? WHERE session_id = ?",
                    (now, now, session_id),
                )
                conn.commit()

            await self._run(_op)
        except Exception as e:
            logger.error(f"Error ending session {session_id}: {e}")

    async def add_message(self, session_id: str, role: str, content: str) -> None:
        """Add a message to a session and update its last activity."""
        if not self.is_connected:
            return
        try:
            def _op(conn: sqlite3.Connection) -> None:
                now = time.time()
                conn.execute(
                    "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
                    (session_id, role, content, now),
                )
                conn.execute(
                    "UPDATE sessions SET last_activity = ? WHERE session_id = ?",
                    (now, session_id),
                )
                conn.commit()

            await self._run(_op)
        except Exception as e:
            logger.error(f"Error adding message for session {session_id}: {e}")

    async def get_recent_messages(self, session_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Get recent messages for a session in chronological order."""
        if not self.is_connected:
            return []
        try:
            def _op(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
                rows = conn.execute(
                    """
                    SELECT role, content
                    FROM messages
                    WHERE session_id = ?
                    ORDER BY timestamp DESC, id DESC
                    LIMIT ?
                    """,
                    (session_id, limit),
                ).fetchall()
                return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

            return await self._run(_op)
        except Exception as e:
            logger.error(f"Error fetching recent messages for {session_id}: {e}")
            return []

    async def get_recent_summaries(self, user_id: str, limit: int = 3) -> List[Dict[str, Any]]:
        """Get recent session summaries for a user."""
        if not self.is_connected:
            return []
        try:
            def _op(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
                rows = conn.execute(
                    """
                    SELECT id, session_id, user_id, topics, decisions, unresolved, mood, summary_text, created_at
                    FROM session_summaries
                    WHERE user_id = ?
                    ORDER BY created_at DESC, id DESC
                    LIMIT ?
                    """,
                    (user_id, limit),
                ).fetchall()
                return [
                    {
                        "id": r["id"],
                        "session_id": r["session_id"],
                        "user_id": r["user_id"],
                        "topics": _from_json(r["topics"]),
                        "decisions": _from_json(r["decisions"]),
                        "unresolved": _from_json(r["unresolved"]),
                        "mood": r["mood"],
                        "summary_text": r["summary_text"],
                        "created_at": r["created_at"],
                    }
                    for r in rows
                ]

            return await self._run(_op)
        except Exception as e:
            logger.error(f"Error fetching summaries for user {user_id}: {e}")
            return []

    async def get_user_facts(self, user_id: str, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get long-term user facts."""
        if not self.is_connected:
            return []
        try:
            def _op(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
                if category:
                    rows = conn.execute(
                        """
                        SELECT id, user_id, fact_text, category, confidence, source_session_id, created_at, updated_at
                        FROM long_term_memories
                        WHERE user_id = ? AND category = ?
                        ORDER BY updated_at DESC, id DESC
                        """,
                        (user_id, category),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT id, user_id, fact_text, category, confidence, source_session_id, created_at, updated_at
                        FROM long_term_memories
                        WHERE user_id = ?
                        ORDER BY updated_at DESC, id DESC
                        """,
                        (user_id,),
                    ).fetchall()
                return [dict(r) for r in rows]

            return await self._run(_op)
        except Exception as e:
            logger.error(f"Error fetching facts for user {user_id}: {e}")
            return []

    async def add_fact(
        self,
        user_id: str,
        fact_text: str,
        category: str,
        confidence: float,
        source_session_id: Optional[str] = None,
    ) -> Optional[int]:
        """Add a long-term memory fact."""
        if not self.is_connected:
            return None
        try:
            def _op(conn: sqlite3.Connection) -> Optional[int]:
                now = time.time()
                self._ensure_user_sync(conn, user_id)
                cursor = conn.execute(
                    """
                    INSERT INTO long_term_memories (
                        user_id, fact_text, category, confidence, source_session_id, created_at, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (user_id, fact_text, category, confidence, source_session_id, now, now),
                )
                conn.commit()
                return cursor.lastrowid

            return await self._run(_op)
        except Exception as e:
            logger.error(f"Error adding fact for user {user_id}: {e}")
            return None

    async def update_fact(self, fact_id: int, fact_text: str, confidence: float) -> None:
        """Update an existing fact."""
        if not self.is_connected:
            return
        try:
            def _op(conn: sqlite3.Connection) -> None:
                conn.execute(
                    """
                    UPDATE long_term_memories
                    SET fact_text = ?, confidence = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (fact_text, confidence, time.time(), fact_id),
                )
                conn.commit()

            await self._run(_op)
        except Exception as e:
            logger.error(f"Error updating fact {fact_id}: {e}")

    async def delete_fact(self, fact_id: int) -> None:
        """Delete a specific fact."""
        if not self.is_connected:
            return
        try:
            def _op(conn: sqlite3.Connection) -> None:
                conn.execute("DELETE FROM long_term_memories WHERE id = ?", (fact_id,))
                conn.commit()

            await self._run(_op)
        except Exception as e:
            logger.error(f"Error deleting fact {fact_id}: {e}")

    async def delete_all_user_facts(self, user_id: str) -> None:
        """Delete all facts for a user."""
        if not self.is_connected:
            return
        try:
            def _op(conn: sqlite3.Connection) -> None:
                conn.execute("DELETE FROM long_term_memories WHERE user_id = ?", (user_id,))
                conn.commit()

            await self._run(_op)
        except Exception as e:
            logger.error(f"Error deleting all facts for user {user_id}: {e}")

    async def add_session_summary(
        self,
        session_id: str,
        user_id: str,
        topics: Any,
        decisions: Any,
        unresolved: Any,
        mood: Optional[str],
        summary_text: str,
    ) -> None:
        """Add or update a session summary."""
        if not self.is_connected:
            return
        try:
            def _op(conn: sqlite3.Connection) -> None:
                now = time.time()
                self._ensure_user_sync(conn, user_id)
                conn.execute(
                    """
                    INSERT INTO session_summaries (
                        session_id, user_id, topics, decisions, unresolved, mood, summary_text, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        user_id = excluded.user_id,
                        topics = excluded.topics,
                        decisions = excluded.decisions,
                        unresolved = excluded.unresolved,
                        mood = excluded.mood,
                        summary_text = excluded.summary_text
                    """,
                    (
                        session_id,
                        user_id,
                        _to_json(topics),
                        _to_json(decisions),
                        _to_json(unresolved),
                        mood,
                        summary_text,
                        now,
                    ),
                )
                conn.commit()

            await self._run(_op)
        except Exception as e:
            logger.error(f"Error adding summary for session {session_id}: {e}")

    async def delete_session_summary(self, session_id: str) -> None:
        """Delete a session summary."""
        if not self.is_connected:
            return
        try:
            def _op(conn: sqlite3.Connection) -> None:
                conn.execute("DELETE FROM session_summaries WHERE session_id = ?", (session_id,))
                conn.commit()

            await self._run(_op)
        except Exception as e:
            logger.error(f"Error deleting session summary {session_id}: {e}")

    async def list_past_sessions(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """List persisted sessions for a user joined with summaries and message counts."""
        if not self.is_connected:
            return []
        try:
            def _op(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
                rows = conn.execute(
                    """
                    SELECT
                        s.session_id,
                        s.user_id,
                        s.persona_id,
                        s.persona_name,
                        s.status,
                        s.created_at,
                        s.last_activity,
                        s.ended_at,
                        ss.summary_text,
                        ss.topics,
                        ss.decisions,
                        ss.unresolved,
                        ss.mood,
                        COALESCE(mc.message_count, 0) AS message_count
                    FROM sessions s
                    LEFT JOIN session_summaries ss ON ss.session_id = s.session_id
                    LEFT JOIN (
                        SELECT session_id, COUNT(*) AS message_count
                        FROM messages
                        GROUP BY session_id
                    ) mc ON mc.session_id = s.session_id
                    WHERE s.user_id = ?
                    ORDER BY s.created_at DESC
                    LIMIT ?
                    """,
                    (user_id, limit),
                ).fetchall()
                results: List[Dict[str, Any]] = []
                for r in rows:
                    results.append({
                        "session_id": r["session_id"],
                        "user_id": r["user_id"],
                        "persona_id": r["persona_id"],
                        "persona_name": r["persona_name"],
                        "status": r["status"],
                        "created_at": r["created_at"],
                        "last_activity": r["last_activity"],
                        "ended_at": r["ended_at"],
                        "duration_seconds": _compute_duration(
                            r["created_at"], r["last_activity"], r["ended_at"]
                        ),
                        "message_count": r["message_count"],
                        "summary_text": r["summary_text"],
                        "topics": _from_json(r["topics"]),
                        "decisions": _from_json(r["decisions"]),
                        "unresolved": _from_json(r["unresolved"]),
                        "mood": r["mood"],
                    })
                return results

            return await self._run(_op)
        except Exception as e:
            logger.error(f"Error listing past sessions for user {user_id}: {e}")
            return []

    async def get_session_transcript(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get session metadata, summary (if any), and ordered messages."""
        if not self.is_connected:
            return None
        try:
            def _op(conn: sqlite3.Connection) -> Optional[Dict[str, Any]]:
                session_row = conn.execute(
                    """
                    SELECT
                        s.session_id,
                        s.user_id,
                        s.persona_id,
                        s.persona_name,
                        s.status,
                        s.created_at,
                        s.last_activity,
                        s.ended_at,
                        ss.summary_text,
                        ss.topics,
                        ss.decisions,
                        ss.unresolved,
                        ss.mood
                    FROM sessions s
                    LEFT JOIN session_summaries ss ON ss.session_id = s.session_id
                    WHERE s.session_id = ?
                    """,
                    (session_id,),
                ).fetchone()
                if session_row is None:
                    return None

                msg_rows = conn.execute(
                    """
                    SELECT id, role, content, timestamp
                    FROM messages
                    WHERE session_id = ?
                    ORDER BY timestamp ASC, id ASC
                    """,
                    (session_id,),
                ).fetchall()

                return {
                    "session_id": session_row["session_id"],
                    "user_id": session_row["user_id"],
                    "persona_id": session_row["persona_id"],
                    "persona_name": session_row["persona_name"],
                    "status": session_row["status"],
                    "created_at": session_row["created_at"],
                    "last_activity": session_row["last_activity"],
                    "ended_at": session_row["ended_at"],
                    "duration_seconds": _compute_duration(
                        session_row["created_at"],
                        session_row["last_activity"],
                        session_row["ended_at"],
                    ),
                    "summary_text": session_row["summary_text"],
                    "topics": _from_json(session_row["topics"]),
                    "decisions": _from_json(session_row["decisions"]),
                    "unresolved": _from_json(session_row["unresolved"]),
                    "mood": session_row["mood"],
                    "messages": [
                        {
                            "id": m["id"],
                            "role": m["role"],
                            "content": m["content"],
                            "timestamp": m["timestamp"],
                        }
                        for m in msg_rows
                    ],
                }

            return await self._run(_op)
        except Exception as e:
            logger.error(f"Error fetching transcript for session {session_id}: {e}")
            return None

    async def delete_session_record(self, session_id: str) -> bool:
        """Delete a persisted session record (cascades messages and summary)."""
        if not self.is_connected:
            return False
        try:
            def _op(conn: sqlite3.Connection) -> bool:
                cursor = conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
                conn.commit()
                return cursor.rowcount > 0

            return await self._run(_op)
        except Exception as e:
            logger.error(f"Error deleting session record {session_id}: {e}")
            return False

    async def clear_user_history(self, user_id: str) -> None:
        """Delete all persisted sessions, messages, and summaries for a user."""
        if not self.is_connected:
            return
        try:
            def _op(conn: sqlite3.Connection) -> None:
                conn.execute("DELETE FROM session_summaries WHERE user_id = ?", (user_id,))
                conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
                conn.commit()

            await self._run(_op)
        except Exception as e:
            logger.error(f"Error clearing history for user {user_id}: {e}")

    async def get_setting(self, key: str) -> Optional[str]:
        """Get a setting value by key, or None if not present."""
        if not self.is_connected:
            return None
        try:
            def _op(conn: sqlite3.Connection) -> Optional[str]:
                row = conn.execute(
                    "SELECT value FROM settings WHERE key = ?",
                    (key,),
                ).fetchone()
                return row["value"] if row is not None else None

            return await self._run(_op)
        except Exception as e:
            logger.error(f"Error fetching setting {key}: {e}")
            return None

    async def set_setting(self, key: str, value: str) -> None:
        """Create or update a setting value."""
        if not self.is_connected:
            return
        try:
            def _op(conn: sqlite3.Connection) -> None:
                conn.execute(
                    """
                    INSERT INTO settings (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value = excluded.value,
                        updated_at = excluded.updated_at
                    """,
                    (key, value, time.time()),
                )
                conn.commit()

            await self._run(_op)
        except Exception as e:
            logger.error(f"Error saving setting {key}: {e}")

    async def delete_setting(self, key: str) -> None:
        """Delete a setting by key."""
        if not self.is_connected:
            return
        try:
            def _op(conn: sqlite3.Connection) -> None:
                conn.execute("DELETE FROM settings WHERE key = ?", (key,))
                conn.commit()

            await self._run(_op)
        except Exception as e:
            logger.error(f"Error deleting setting {key}: {e}")

    async def get_experiments_settings(self) -> Dict[str, Any]:
        """Load persisted experiments settings merged over defaults."""
        merged = DEFAULT_EXPERIMENTS_SETTINGS.copy()
        raw = await self.get_setting("experiments")
        if not raw:
            return merged
        parsed = _from_json(raw)
        if isinstance(parsed, dict):
            for key, value in parsed.items():
                if key in DEFAULT_EXPERIMENTS_SETTINGS:
                    merged[key] = value
        return merged

    async def save_experiments_settings(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """Merge known experiments settings updates, normalize base_url, and persist atomically."""
        if not self.is_connected:
            merged = DEFAULT_EXPERIMENTS_SETTINGS.copy()
            if updates:
                for key, value in updates.items():
                    if key in DEFAULT_EXPERIMENTS_SETTINGS:
                        merged[key] = value
            merged["base_url"] = normalize_openai_base_url(merged.get("base_url"))
            return merged

        def _op(conn: sqlite3.Connection) -> Dict[str, Any]:
            merged = DEFAULT_EXPERIMENTS_SETTINGS.copy()
            row = conn.execute(
                "SELECT value FROM settings WHERE key = ?",
                ("experiments",),
            ).fetchone()
            raw = row["value"] if row is not None else None
            if raw:
                parsed = _from_json(raw)
                if isinstance(parsed, dict):
                    for key, value in parsed.items():
                        if key in DEFAULT_EXPERIMENTS_SETTINGS:
                            merged[key] = value
            if updates:
                for key, value in updates.items():
                    if key in DEFAULT_EXPERIMENTS_SETTINGS:
                        merged[key] = value
            merged["base_url"] = normalize_openai_base_url(merged.get("base_url"))
            conn.execute(
                """
                INSERT INTO settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                ("experiments", json.dumps(merged), time.time()),
            )
            conn.commit()
            return merged

        return await self._run(_op)

    async def get_nsfw_prompt_override(self, persona_id: str) -> Optional[str]:
        """Get custom NSFW prompt override for a persona."""
        return await self.get_setting(f"nsfw_prompt_{persona_id}")

    async def save_nsfw_prompt_override(self, persona_id: str, prompt: str) -> str:
        """Persist custom NSFW prompt override for a persona and return it."""
        await self.set_setting(f"nsfw_prompt_{persona_id}", prompt)
        return prompt

    async def delete_nsfw_prompt_override(self, persona_id: str) -> None:
        """Delete custom NSFW prompt override for a persona."""
        await self.delete_setting(f"nsfw_prompt_{persona_id}")


# Transitional alias until remaining modules migrate imports from SupabaseService
SupabaseService = SQLiteService
