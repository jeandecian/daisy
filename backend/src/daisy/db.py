"""SQLite persistence for chat sessions, messages, and squashed themes (standard library only)."""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from daisy.schema import DEFAULT_SESSION_TITLE

DEFAULT_DB_PATH: Final[Path] = Path("data/daisy.db")
VALID_ROLES: Final[frozenset[str]] = frozenset({"user", "assistant", "system"})
SQLITE_TIMEOUT_SECONDS: Final[float] = 5.0
LEGACY_SESSION_TITLE: Final[str] = "Earlier messages"
TITLE_MAX_CHARS: Final[int] = 60
THEME_PROMPT_MAX_CHARS: Final[int] = 2000
_MESSAGE_FIELDS: Final[str] = (
    "id, role, content, model, created_at, session_id, "
    "prompt_tokens, completion_tokens, eval_duration_ms, is_pinned"
)
# Nullable token columns added after the original schema, in migration order.
_USAGE_COLUMNS: Final[tuple[tuple[str, str], ...]] = (
    ("prompt_tokens", "INTEGER"),
    ("completion_tokens", "INTEGER"),
    ("eval_duration_ms", "REAL"),
)
# Pin flag, added after the usage columns. is_pinned is 0 or 1; NOT NULL with a default of 0 means
# existing rows are unpinned.
_PIN_COLUMNS: Final[tuple[tuple[str, str], ...]] = (
    ("is_pinned", "INTEGER NOT NULL DEFAULT 0"),
)
# Column retired by the theme refactor. Dropped by _migrate when present.
_RETIRED_MESSAGE_COLUMNS: Final[tuple[str, ...]] = ("squashed_summary",)

_SCHEMA: Final[str] = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    model TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_created_at ON messages (created_at, id);
CREATE TABLE IF NOT EXISTS squashed_themes (
    id INTEGER PRIMARY KEY,
    theme_name TEXT UNIQUE,
    refined_prompt TEXT,
    last_updated TIMESTAMP
);
"""


def _resolve(db_path: Path | None) -> Path:
    return DEFAULT_DB_PATH if db_path is None else Path(db_path)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=SQLITE_TIMEOUT_SECONDS)
    conn.row_factory = sqlite3.Row
    # synchronous is per-connection, so it is set on every connection.
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def _migrate(conn: sqlite3.Connection) -> None:
    """Add messages columns once, drop retired ones, then ensure indices.

    Order: session_id, token usage, pin flag, then retired column removal. Messages that predate
    session_id move into one legacy session.
    """
    columns = {row["name"] for row in conn.execute("PRAGMA table_info(messages)")}
    if "session_id" not in columns:
        conn.execute(
            "ALTER TABLE messages ADD COLUMN session_id INTEGER REFERENCES sessions(id)"
        )
        existing = conn.execute("SELECT 1 FROM messages LIMIT 1").fetchone()
        if existing is not None:
            now = _now()
            cursor = conn.execute(
                "INSERT INTO sessions (title, created_at, updated_at) VALUES (?, ?, ?)",
                (LEGACY_SESSION_TITLE, now, now),
            )
            conn.execute("UPDATE messages SET session_id = ?", (cursor.lastrowid,))
    for name, declaration in _USAGE_COLUMNS:
        if name not in columns:
            conn.execute(f"ALTER TABLE messages ADD COLUMN {name} {declaration}")
    for name, declaration in _PIN_COLUMNS:
        if name not in columns:
            conn.execute(f"ALTER TABLE messages ADD COLUMN {name} {declaration}")
    for name in _RETIRED_MESSAGE_COLUMNS:
        if name in columns:
            conn.execute(f"ALTER TABLE messages DROP COLUMN {name}")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_messages_session "
        "ON messages (session_id, created_at, id)"
    )


def init_db(db_path: Path | None = None) -> Path:
    """Create the parent directory, WAL-mode database file, tables, indices, and migrations.

    Safe to call repeatedly. Returns the resolved database path.
    """
    path = _resolve(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = _connect(path)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(_SCHEMA)
        _migrate(conn)
        conn.commit()
    finally:
        conn.close()
    return path


def _title_from(content: str) -> str:
    """Derive a short sidebar title from the first user message."""
    collapsed = " ".join(content.split())
    if not collapsed:
        return DEFAULT_SESSION_TITLE
    return collapsed[:TITLE_MAX_CHARS]


def _touch_session(
    conn: sqlite3.Connection, session_id: int, role: str, content: str, moment: str
) -> None:
    """Bump a session's updated_at and title it from its first user message.

    Raises ValueError when the session does not exist.
    """
    row = conn.execute(
        "SELECT title FROM sessions WHERE id = ?", (session_id,)
    ).fetchone()
    if row is None:
        raise ValueError(f"unknown session id: {session_id}")
    title: str = row["title"]
    if role == "user" and title == DEFAULT_SESSION_TITLE:
        title = _title_from(content)
    conn.execute(
        "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
        (title, moment, session_id),
    )


def save_message(
    role: str,
    content: str,
    model: str | None = None,
    db_path: Path | None = None,
    session_id: int | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    eval_duration_ms: float | None = None,
) -> int:
    """Insert a message and return its id. Role must be user, assistant, or system.

    When session_id is given, the session must exist and is updated in the same transaction.
    The token fields are stored as given, so None means the stream reported no counts.
    New messages are unpinned.
    """
    if role not in VALID_ROLES:
        raise ValueError(f"invalid role: {role!r}")
    path = init_db(db_path)
    created_at = _now()
    conn = _connect(path)
    try:
        with conn:
            if session_id is not None:
                _touch_session(conn, session_id, role, content, created_at)
            cursor = conn.execute(
                "INSERT INTO messages (role, content, model, created_at, session_id, "
                "prompt_tokens, completion_tokens, eval_duration_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    role,
                    content,
                    model,
                    created_at,
                    session_id,
                    prompt_tokens,
                    completion_tokens,
                    eval_duration_ms,
                ),
            )
            message_id = cursor.lastrowid
    finally:
        conn.close()
    if message_id is None:
        raise RuntimeError("SQLite did not return an id for the inserted message")
    return message_id


def _synthesize_local(existing: str | None, new_context: str) -> str:
    """Local stand-in for the LLM synthesis step. Deterministic, no model call.

    Appends the new context to the existing refined prompt, drops lines already present, and keeps
    the newest THEME_PROMPT_MAX_CHARS characters. Replace the body with a real model call when one
    is wired in; the signature and the caller stay the same.
    """
    pieces: list[str] = []
    seen: set[str] = set()
    for block in ((existing or "").splitlines(), new_context.splitlines()):
        for line in block:
            cleaned = " ".join(line.split())
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                pieces.append(cleaned)
    merged = "\n".join(pieces)
    return merged[-THEME_PROMPT_MAX_CHARS:]


def upsert_theme_prompt(
    theme_name: str, new_context: str, db_path: Path | None = None
) -> str:
    """Create or refine the refined prompt for a theme and return the stored text.

    Reads the existing refined_prompt for theme_name, synthesizes it with new_context, and writes
    the result with a fresh last_updated. theme_name is unique, so a second call updates the row.
    """
    name = theme_name.strip()
    if not name:
        raise ValueError("theme_name must not be blank")
    path = init_db(db_path)
    conn = _connect(path)
    try:
        with conn:
            row = conn.execute(
                "SELECT refined_prompt FROM squashed_themes WHERE theme_name = ?", (name,)
            ).fetchone()
            existing: str | None = None if row is None else row["refined_prompt"]
            refined = _synthesize_local(existing, new_context)
            conn.execute(
                "INSERT INTO squashed_themes (theme_name, refined_prompt, last_updated) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(theme_name) DO UPDATE SET "
                "refined_prompt = excluded.refined_prompt, last_updated = excluded.last_updated",
                (name, refined, _now()),
            )
    finally:
        conn.close()
    return refined


def get_theme_prompt(theme_name: str, db_path: Path | None = None) -> dict[str, Any] | None:
    """Return one theme row by name, or None when it does not exist."""
    path = init_db(db_path)
    conn = _connect(path)
    try:
        row = conn.execute(
            "SELECT id, theme_name, refined_prompt, last_updated "
            "FROM squashed_themes WHERE theme_name = ?",
            (theme_name.strip(),),
        ).fetchone()
    finally:
        conn.close()
    return None if row is None else dict(row)


def set_message_pinned(
    message_id: int,
    pinned: bool,
    db_path: Path | None = None,
    theme_name: str | None = None,
) -> bool:
    """Set a message's is_pinned flag. Returns True when the message exists, False otherwise.

    When pinned is True and theme_name is given, the message content is fed into
    upsert_theme_prompt for that theme. Unpinning never triggers refinement.
    """
    path = init_db(db_path)
    conn = _connect(path)
    content: str | None = None
    try:
        with conn:
            cursor = conn.execute(
                "UPDATE messages SET is_pinned = ? WHERE id = ?",
                (1 if pinned else 0, message_id),
            )
            updated = cursor.rowcount
            if updated > 0 and pinned and theme_name is not None:
                row = conn.execute(
                    "SELECT content FROM messages WHERE id = ?", (message_id,)
                ).fetchone()
                content = None if row is None else row["content"]
    finally:
        conn.close()
    if updated > 0 and pinned and theme_name is not None and content is not None:
        upsert_theme_prompt(theme_name, content, db_path=path)
    return updated > 0


def get_history(
    limit: int = 50,
    db_path: Path | None = None,
    session_id: int | None = None,
) -> list[dict[str, Any]]:
    """Return the most recent `limit` messages, ordered by created_at ascending.

    When session_id is given, only that session's messages are returned.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    path = init_db(db_path)
    where = "" if session_id is None else "WHERE session_id = ?"
    params: tuple[int, ...] = (limit,) if session_id is None else (session_id, limit)
    conn = _connect(path)
    try:
        rows = conn.execute(
            f"""
            SELECT {_MESSAGE_FIELDS} FROM (
                SELECT {_MESSAGE_FIELDS}
                FROM messages
                {where}
                ORDER BY created_at DESC, id DESC
                LIMIT ?
            )
            ORDER BY created_at ASC, id ASC
            """,
            params,
        ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]


def create_session(
    title: str = DEFAULT_SESSION_TITLE, db_path: Path | None = None
) -> dict[str, Any]:
    """Insert a new session and return it."""
    path = init_db(db_path)
    now = _now()
    conn = _connect(path)
    try:
        with conn:
            cursor = conn.execute(
                "INSERT INTO sessions (title, created_at, updated_at) VALUES (?, ?, ?)",
                (title, now, now),
            )
            session_id = cursor.lastrowid
    finally:
        conn.close()
    if session_id is None:
        raise RuntimeError("SQLite did not return an id for the new session")
    session = get_session(session_id, db_path=path)
    if session is None:
        raise RuntimeError("created session could not be read back")
    return session


def list_sessions(db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return all sessions, most recently updated first."""
    path = init_db(db_path)
    conn = _connect(path)
    try:
        rows = conn.execute(
            """
            SELECT id, title, created_at, updated_at FROM sessions
            ORDER BY updated_at DESC, id DESC
            """
        ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows]


def get_session(session_id: int, db_path: Path | None = None) -> dict[str, Any] | None:
    """Return one session by id, or None when it does not exist."""
    path = init_db(db_path)
    conn = _connect(path)
    try:
        row = conn.execute(
            "SELECT id, title, created_at, updated_at FROM sessions WHERE id = ?",
            (session_id,),
        ).fetchone()
    finally:
        conn.close()
    return None if row is None else dict(row)


def delete_session(session_id: int, db_path: Path | None = None) -> bool:
    """Delete a session and all of its messages in one transaction.

    Returns True when the session was deleted, False when no such session exists.
    """
    path = init_db(db_path)
    conn = _connect(path)
    try:
        with conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            cursor = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            deleted = cursor.rowcount
    finally:
        conn.close()
    return deleted > 0
