"""Tests for multi-turn history: a strict FIFO sliding window over prior session turns."""

import json
from pathlib import Path
from typing import Any

import httpx
from daisy.client import iter_sse
from daisy.db import create_session, save_message
from daisy.main import create_app
from daisy.ollama_stream import (
    SYSTEM_PROMPT,
    estimate_tokens,
    select_history,
    window_budget,
)
from fastapi.testclient import TestClient

TOKEN = "test-secret"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
TOKEN_LINE = '{"message": {"content": "ok"}, "done": false}'
COUNTED_DONE = '{"done": true, "prompt_eval_count": 20, "eval_count": 5}'

# Each 400-character message is 100 estimated tokens plus 4 overhead, so 104 per message.
MESSAGE_CHARS = 400
MESSAGE_COST = 104


def ollama_transport(captured: list[dict[str, Any]]) -> httpx.MockTransport:
    body = f"{TOKEN_LINE}\n{COUNTED_DONE}".encode()

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(200, content=body)

    return httpx.MockTransport(handler)


def sized(index: int, chars: int = MESSAGE_CHARS) -> dict[str, str]:
    """A user message whose text is `index` followed by filler, of a fixed length."""
    return {"role": "user", "content": str(index) + "x" * (chars - len(str(index)))}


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


def test_usage_event_reports_history_messages_kept(tmp_path: Path) -> None:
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


def test_window_budget_reserves_quarter_and_fixed_text() -> None:
    assert window_budget(1000, "") == 750
    assert window_budget(1000, "x" * 400) == 650


def test_fifo_evicts_oldest_one_at_a_time_until_remaining_fit() -> None:
    # Budget 750 fits seven 104-token messages (728). Only the three oldest are evicted.
    history = [sized(i) for i in range(10)]

    selected = select_history(history, num_ctx=1000, fixed_text="")

    assert selected == history[-7:]


def test_fifo_keeps_everything_when_it_all_fits() -> None:
    history = [sized(i) for i in range(3)]

    assert select_history(history, num_ctx=1000, fixed_text="") == history


def test_fifo_fixed_text_reduces_how_many_turns_fit() -> None:
    # 400 characters of fixed text leaves 650, which fits six messages (624), not seven.
    history = [sized(i) for i in range(10)]

    selected = select_history(history, num_ctx=1000, fixed_text="x" * 400)

    assert selected == history[-6:]


def test_fifo_oversized_old_message_evicts_only_itself_and_older() -> None:
    # The big message is older than the newer messages, so it is evicted with its elders while
    # the recent messages that still fit are kept, not everything.
    history = [
        sized(0),
        sized(1, chars=4000),
        sized(2),
        sized(3),
    ]

    selected = select_history(history, num_ctx=1000, fixed_text="")

    assert selected == [history[2], history[3]]


def test_fifo_drops_everything_only_when_newest_alone_does_not_fit() -> None:
    history = [sized(0), sized(1, chars=4000)]

    assert select_history(history, num_ctx=1000, fixed_text="") == []


def test_fifo_empty_history_yields_empty_window() -> None:
    assert select_history([], num_ctx=1000, fixed_text="") == []


def test_stream_trims_history_to_window_before_sending(tmp_path: Path) -> None:
    db_path = tmp_path / "daisy.db"
    session_id = create_session(db_path=db_path)["id"]
    for index in range(10):
        save_message(
            "user" if index % 2 == 0 else "assistant",
            sized(index)["content"],
            db_path=db_path,
            session_id=session_id,
        )
    captured: list[dict[str, Any]] = []
    client = TestClient(create_app(TOKEN, ollama_transport(captured), db_path=db_path))

    response = client.post(
        "/chat/stream",
        json={"message": "now", "session_id": session_id, "num_ctx": 1000},
        headers=AUTH,
    )

    # The fixed text (system prompt plus current message) shrinks the budget, so the expected
    # kept count is derived from the same budget rather than hardcoded.
    budget = window_budget(1000, SYSTEM_PROMPT + "now")
    kept_count = min(10, budget // MESSAGE_COST)
    sent = captured[0]["messages"]
    kept = sent[1:-1]
    assert kept == [
        {"role": "user" if i % 2 == 0 else "assistant", "content": sized(i)["content"]}
        for i in range(10 - kept_count, 10)
    ]
    assert sent[-1] == {"role": "user", "content": "now"}
    usage = [json.loads(data) for name, data in iter_sse(response.text.splitlines()) if name == "usage"]
    assert usage[0]["history_messages"] == kept_count
