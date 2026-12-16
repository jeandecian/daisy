"""Tests for SQLite persistence: init, WAL mode, messages, sessions, and migration."""

import sqlite3
from pathlib import Path

import pytest
from daisy.db import (
    create_session,
    get_history,
    get_session,
    init_db,
    list_sessions,
    save_message,
)
from daisy.schema import DEFAULT_SESSION_TITLE

MESSAGE_COLUMNS = [
    "id",
    "role",
    "content",
    "model",
    "created_at",
    "session_id",
    "prompt_tokens",
    "completion_tokens",
    "eval_duration_ms",
]


def test_init_db_creates_parent_directory_and_file(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "dir" / "daisy.db"
    assert init_db(db_path) == db_path
    assert db_path.is_file()


def test_init_db_is_idempotent(tmp_path: Path) -> None:
    db_path = tmp_path / "daisy.db"
    init_db(db_path)
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    try:
        columns = [row[1] for row in conn.execute("PRAGMA table_info(messages)")]
    finally:
        conn.close()
    assert columns == MESSAGE_COLUMNS


def test_database_uses_wal_mode(tmp_path: Path) -> None:
    db_path = tmp_path / "daisy.db"
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        conn.close()
    assert mode == "wal"


def test_save_and_get_history_round_trip(tmp_path: Path) -> None:
    db_path = tmp_path / "daisy.db"
    first = save_message("user", "hi", model="m1", db_path=db_path)
    second = save_message("assistant", "hello", model="m1", db_path=db_path)
    third = save_message("system", "be brief", db_path=db_path)
    assert first < second < third

    history = get_history(db_path=db_path)
    assert [row["role"] for row in history] == ["user", "assistant", "system"]
    assert history[0]["content"] == "hi"
    assert history[0]["model"] == "m1"
    assert history[2]["model"] is None
    assert history[0]["created_at"].endswith("+00:00")
    assert [row["id"] for row in history] == [first, second, third]
    assert all(row["session_id"] is None for row in history)
    assert all(row["prompt_tokens"] is None for row in history)


def test_get_history_returns_most_recent_limit_in_ascending_order(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "daisy.db"
    for index in range(5):
        save_message("user", f"msg {index}", db_path=db_path)
    history = get_history(limit=2, db_path=db_path)
    assert [row["content"] for row in history] == ["msg 3", "msg 4"]


def test_save_message_rejects_unknown_role(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save_message("robot", "hi", db_path=tmp_path / "daisy.db")


def test_get_history_rejects_non_positive_limit(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        get_history(limit=0, db_path=tmp_path / "daisy.db")


def test_create_session_uses_default_title(tmp_path: Path) -> None:
    db_path = tmp_path / "daisy.db"
    session = create_session(db_path=db_path)
    assert session["title"] == DEFAULT_SESSION_TITLE
    assert session["created_at"].endswith("+00:00")
    assert session["updated_at"] == session["created_at"]


def test_get_session_returns_none_for_unknown_id(tmp_path: Path) -> None:
    assert get_session(999, db_path=tmp_path / "daisy.db") is None


def test_list_sessions_orders_by_most_recently_updated(tmp_path: Path) -> None:
    db_path = tmp_path / "daisy.db"
    first = create_session(title="First", db_path=db_path)
    second = create_session(title="Second", db_path=db_path)
    save_message("user", "hello", db_path=db_path, session_id=first["id"])
    ids = [row["id"] for row in list_sessions(db_path=db_path)]
    assert ids == [first["id"], second["id"]]


def test_first_user_message_titles_the_session(tmp_path: Path) -> None:
    db_path = tmp_path / "daisy.db"
    session = create_session(db_path=db_path)
    save_message(
        "user",
        "  Plan   my trip\nto Lisbon  ",
        db_path=db_path,
        session_id=session["id"],
    )
    save_message("user", "A later question", db_path=db_path, session_id=session["id"])
    stored = get_session(session["id"], db_path=db_path)
    assert stored is not None
    assert stored["title"] == "Plan my trip to Lisbon"


def test_save_message_rejects_unknown_session(tmp_path: Path) -> None:
    db_path = tmp_path / "daisy.db"
    with pytest.raises(ValueError):
        save_message("user", "hi", db_path=db_path, session_id=999)
    assert get_history(db_path=db_path) == []


def test_get_history_scopes_to_session(tmp_path: Path) -> None:
    db_path = tmp_path / "daisy.db"
    alpha = create_session(title="Alpha", db_path=db_path)
    beta = create_session(title="Beta", db_path=db_path)
    save_message("user", "alpha one", db_path=db_path, session_id=alpha["id"])
    save_message("user", "beta one", db_path=db_path, session_id=beta["id"])
    save_message("user", "alpha two", db_path=db_path, session_id=alpha["id"])

    alpha_only = get_history(db_path=db_path, session_id=alpha["id"])
    assert [row["content"] for row in alpha_only] == ["alpha one", "alpha two"]
    assert all(row["session_id"] == alpha["id"] for row in alpha_only)
    assert len(get_history(db_path=db_path)) == 3


def test_init_db_migrates_legacy_messages_into_earlier_session(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                model TEXT,
                created_at TEXT NOT NULL
            );
            INSERT INTO messages (role, content, model, created_at)
            VALUES ('user', 'old', 'm1', '2026-01-01T00:00:00+00:00');
            """
        )
        conn.commit()
    finally:
        conn.close()

    init_db(db_path)
    init_db(db_path)
    sessions = list_sessions(db_path=db_path)
    assert [row["title"] for row in sessions] == ["Earlier messages"]
    history = get_history(db_path=db_path)
    assert history[0]["content"] == "old"
    assert history[0]["session_id"] == sessions[0]["id"]
