"""Tests for Ollama token usage: parsing, the usage SSE event, persistence, and num_ctx."""

import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest
from daisy.client import iter_sse
from daisy.db import get_history, init_db, save_message
from daisy.main import create_app
from daisy.ollama_stream import build_usage
from daisy.schema import DEFAULT_NUM_CTX, ChatRequest, UsageData
from fastapi.testclient import TestClient
from pydantic import ValidationError

TOKEN = "test-secret"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
TOKEN_LINE = '{"message": {"content": "Hello"}, "done": false}'
# 2,000,000,000 ns is 2000 ms.
COUNTED_DONE = (
    '{"done": true, "prompt_eval_count": 12, "eval_count": 30, '
    '"eval_duration": 2000000000}'
)


def ollama_transport(
    lines: list[str],
    captured: list[dict[str, Any]] | None = None,
) -> httpx.MockTransport:
    body = "\n".join(lines).encode()

    def handler(request: httpx.Request) -> httpx.Response:
        if captured is not None:
            captured.append(json.loads(request.content))
        return httpx.Response(200, content=body)

    return httpx.MockTransport(handler)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "daisy.db"


def test_build_usage_reads_counts_and_context_percent() -> None:
    usage = build_usage(json.loads(COUNTED_DONE), num_ctx=100)
    assert usage == UsageData(
        prompt_tokens=12,
        completion_tokens=30,
        total_tokens=42,
        eval_duration_ms=2000.0,
        context_window_size=100,
        context_usage_percent=42.0,
    )


def test_build_usage_returns_none_without_counts() -> None:
    assert build_usage({"done": True}, num_ctx=DEFAULT_NUM_CTX) is None


def test_build_usage_rejects_bool_and_negative_counts() -> None:
    assert build_usage({"prompt_eval_count": True, "eval_count": 3}, 4096) is None
    assert build_usage({"prompt_eval_count": -1, "eval_count": 3}, 4096) is None


def test_build_usage_leaves_duration_none_when_missing() -> None:
    usage = build_usage({"prompt_eval_count": 1, "eval_count": 2}, num_ctx=4096)
    assert usage is not None
    assert usage.eval_duration_ms is None


def test_usage_data_rejects_negative_counts() -> None:
    with pytest.raises(ValidationError):
        UsageData(
            prompt_tokens=-1,
            completion_tokens=0,
            total_tokens=-1,
            eval_duration_ms=None,
            context_window_size=4096,
            context_usage_percent=0.0,
        )


def test_chat_request_num_ctx_is_optional_and_bounded() -> None:
    assert ChatRequest(message="hi").num_ctx is None
    with pytest.raises(ValidationError):
        ChatRequest(message="hi", num_ctx=10)


def test_stream_emits_usage_event_before_done(db_path: Path) -> None:
    client = TestClient(
        create_app(TOKEN, ollama_transport([TOKEN_LINE, COUNTED_DONE]), db_path=db_path)
    )
    response = client.post(
        "/chat/stream", json={"message": "hi", "num_ctx": 1000}, headers=AUTH
    )
    events = list(iter_sse(response.text.splitlines()))
    assert [name for name, _ in events[-3:]] == ["token", "usage", "status"]
    assert json.loads(events[-2][1]) == {
        "prompt_tokens": 12,
        "completion_tokens": 30,
        "total_tokens": 42,
        "eval_duration_ms": 2000.0,
        "context_window_size": 1000,
        "context_usage_percent": 4.2,
    }


def test_stream_without_counts_emits_no_usage_event(db_path: Path) -> None:
    client = TestClient(
        create_app(TOKEN, ollama_transport([TOKEN_LINE, '{"done": true}']), db_path=db_path)
    )
    response = client.post("/chat/stream", json={"message": "hi"}, headers=AUTH)
    names = [name for name, _ in iter_sse(response.text.splitlines())]
    assert "usage" not in names
    assert names[-1] == "status"
    history = client.get("/chat/history", headers=AUTH).json()
    assert history[1]["role"] == "assistant"
    assert history[1]["prompt_tokens"] is None


def test_stream_persists_usage_on_assistant_message(db_path: Path) -> None:
    client = TestClient(
        create_app(TOKEN, ollama_transport([TOKEN_LINE, COUNTED_DONE]), db_path=db_path)
    )
    client.post("/chat/stream", json={"message": "hi"}, headers=AUTH)

    history = client.get("/chat/history", headers=AUTH).json()
    assistant = history[1]
    assert assistant["role"] == "assistant"
    assert assistant["prompt_tokens"] == 12
    assert assistant["completion_tokens"] == 30
    assert assistant["eval_duration_ms"] == 2000.0
    assert history[0]["prompt_tokens"] is None


def test_save_message_stores_usage_directly(db_path: Path) -> None:
    save_message(
        "assistant",
        "ok",
        db_path=db_path,
        prompt_tokens=5,
        completion_tokens=7,
        eval_duration_ms=1.5,
    )
    row = get_history(db_path=db_path)[0]
    assert (row["prompt_tokens"], row["completion_tokens"], row["eval_duration_ms"]) == (
        5,
        7,
        1.5,
    )


def test_stream_sends_requested_num_ctx_to_ollama(db_path: Path) -> None:
    captured: list[dict[str, Any]] = []
    client = TestClient(
        create_app(
            TOKEN,
            ollama_transport([TOKEN_LINE, COUNTED_DONE], captured),
            db_path=db_path,
        )
    )
    client.post(
        "/chat/stream", json={"message": "hi", "num_ctx": 2048}, headers=AUTH
    )
    assert captured[0]["options"] == {"num_ctx": 2048}


def test_stream_uses_default_num_ctx_when_unset(db_path: Path) -> None:
    captured: list[dict[str, Any]] = []
    client = TestClient(
        create_app(
            TOKEN,
            ollama_transport([TOKEN_LINE, COUNTED_DONE], captured),
            db_path=db_path,
        )
    )
    response = client.post("/chat/stream", json={"message": "hi"}, headers=AUTH)
    assert captured[0]["options"] == {"num_ctx": DEFAULT_NUM_CTX}
    usage = [data for name, data in iter_sse(response.text.splitlines()) if name == "usage"]
    assert json.loads(usage[0])["context_window_size"] == DEFAULT_NUM_CTX


def test_init_db_adds_usage_columns_to_legacy_table(tmp_path: Path) -> None:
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
    conn = sqlite3.connect(db_path)
    try:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(messages)")}
    finally:
        conn.close()
    assert {"prompt_tokens", "completion_tokens", "eval_duration_ms"} <= columns
    assert get_history(db_path=db_path)[0]["prompt_tokens"] is None
