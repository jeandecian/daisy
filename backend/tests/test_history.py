"""Tests for multi-turn history: prior session turns go to Ollama, trimmed to num_ctx."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from daisy.client import iter_sse
from daisy.db import create_session, save_message
from daisy.main import create_app
from daisy.ollama_stream import SYSTEM_PROMPT, estimate_tokens, select_history
from fastapi.testclient import TestClient

TOKEN = "test-secret"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
TOKEN_LINE = '{"message": {"content": "ok"}, "done": false}'
COUNTED_DONE = '{"done": true, "prompt_eval_count": 20, "eval_count": 5}'


def ollama_transport(captured: list[dict[str, Any]]) -> httpx.MockTransport:
    body = f"{TOKEN_LINE}\n{COUNTED_DONE}".encode()

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, content=body)

    return httpx.MockTransport(handler)


def test_stream_sends_prior_session_turns_in_order(tmp_path: Path) -> None:
    db_path = tmp_path / "daisy.db"
    session_id = create_session(db_path=db_path)["id"]
    save_message("user", "first question", db_path=db_path, session_id=session_id)
    save_message("assistant", "first answer", db_path=db_path, session_id=session_id)
    captured: list[dict[str, Any]] = []
    client = TestClient(create_app(TOKEN, ollama_transport(captured), db_path=db_path))

    client.post(
        "/chat/stream",
        json={"message": "second question", "session_id": session_id},
        headers=AUTH,
    )

    assert captured[0]["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
    ]


def test_usage_event_reports_history_messages_sent(tmp_path: Path) -> None:
    db_path = tmp_path / "daisy.db"
    session_id = create_session(db_path=db_path)["id"]
    save_message("user", "one", db_path=db_path, session_id=session_id)
    save_message("assistant", "two", db_path=db_path, session_id=session_id)
    client = TestClient(create_app(TOKEN, ollama_transport([]), db_path=db_path))

    response = client.post(
        "/chat/stream",
        json={"message": "three", "session_id": session_id},
        headers=AUTH,
    )

    usage = [json.loads(data) for name, data in iter_sse(response.text.splitlines()) if name == "usage"]
    assert usage[0]["history_messages"] == 2


def test_stream_without_session_sends_only_current_message(tmp_path: Path) -> None:
    captured: list[dict[str, Any]] = []
    client = TestClient(
        create_app(TOKEN, ollama_transport(captured), db_path=tmp_path / "daisy.db")
    )

    client.post("/chat/stream", json={"message": "hello"}, headers=AUTH)

    assert captured[0]["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "hello"},
    ]


def test_estimate_tokens_rounds_up_by_four_characters() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcde") == 2


def test_select_history_keeps_newest_messages_that_fit() -> None:
    # Each message is 400 characters: 100 estimated tokens plus 4 overhead, so 104 each.
    # With num_ctx 1000 a quarter (250) is reserved, leaving 750, which fits 7 messages.
    history = [{"role": "user", "content": str(i) + "x" * 399} for i in range(10)]

    selected = select_history(history, num_ctx=1000, fixed_text="")

    assert selected == history[-7:]


def test_select_history_stops_at_first_message_that_does_not_fit() -> None:
    # The oversized message breaks the walk, so the small older one is not kept.
    history = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "y" * 4000},
        {"role": "user", "content": "b"},
    ]

    selected = select_history(history, num_ctx=1000, fixed_text="")

    assert selected == [{"role": "user", "content": "b"}]
