"""Tests for the sessions API and session-scoped chat."""

from pathlib import Path

import httpx
import pytest
from daisy.client import iter_sse
from daisy.db import get_history, save_message
from daisy.main import create_app
from fastapi.testclient import TestClient

TOKEN = "test-secret"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
UI_ORIGIN = "http://127.0.0.1:5173"
REPLY_LINES = [
    '{"message": {"content": "Hi"}, "done": false}',
    '{"done": true}',
]


def ollama_transport(lines: list[str], status: int = 200) -> httpx.MockTransport:
    body = "\n".join(lines).encode()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, content=body)

    return httpx.MockTransport(handler)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "daisy.db"


@pytest.fixture
def client(db_path: Path) -> TestClient:
    return TestClient(create_app(TOKEN, ollama_transport(REPLY_LINES), db_path=db_path))


def test_sessions_routes_require_bearer_token(client: TestClient) -> None:
    assert client.get("/sessions").status_code == 401
    assert client.post("/sessions", json={}).status_code == 401
    assert client.get("/sessions/1/messages").status_code == 401


def test_list_sessions_starts_empty(client: TestClient) -> None:
    response = client.get("/sessions", headers=AUTH)
    assert response.status_code == 200
    assert response.json() == []


def test_create_session_with_default_title(client: TestClient) -> None:
    response = client.post("/sessions", json={}, headers=AUTH)
    assert response.status_code == 201
    body = response.json()
    assert body["title"] == "New chat"
    assert body["id"] >= 1
    assert body["created_at"] == body["updated_at"]


def test_create_session_without_body_uses_default_title(client: TestClient) -> None:
    response = client.post("/sessions", headers=AUTH)
    assert response.status_code == 201
    assert response.json()["title"] == "New chat"


def test_create_session_strips_custom_title(client: TestClient) -> None:
    response = client.post("/sessions", json={"title": "  Research  "}, headers=AUTH)
    assert response.status_code == 201
    assert response.json()["title"] == "Research"


@pytest.mark.parametrize("title", ["", "   "])
def test_create_session_rejects_blank_title(client: TestClient, title: str) -> None:
    response = client.post("/sessions", json={"title": title}, headers=AUTH)
    assert response.status_code == 422


def test_create_session_rejects_overlong_title(client: TestClient) -> None:
    response = client.post("/sessions", json={"title": "x" * 201}, headers=AUTH)
    assert response.status_code == 422


def test_list_sessions_returns_most_recently_updated_first(
    client: TestClient, db_path: Path
) -> None:
    first = client.post("/sessions", json={"title": "First"}, headers=AUTH).json()
    second = client.post("/sessions", json={"title": "Second"}, headers=AUTH).json()
    save_message("user", "bump", db_path=db_path, session_id=first["id"])
    ids = [row["id"] for row in client.get("/sessions", headers=AUTH).json()]
    assert ids == [first["id"], second["id"]]


def test_session_messages_returns_only_that_session(client: TestClient) -> None:
    alpha = client.post("/sessions", json={"title": "Alpha"}, headers=AUTH).json()
    beta = client.post("/sessions", json={"title": "Beta"}, headers=AUTH).json()
    client.post(
        "/chat/stream",
        json={"message": "to alpha", "session_id": alpha["id"]},
        headers=AUTH,
    )
    client.post(
        "/chat/stream",
        json={"message": "to beta", "session_id": beta["id"]},
        headers=AUTH,
    )

    response = client.get(f"/sessions/{alpha['id']}/messages", headers=AUTH)
    assert response.status_code == 200
    rows = response.json()
    assert [(row["role"], row["content"]) for row in rows] == [
        ("user", "to alpha"),
        ("assistant", "Hi"),
    ]
    assert all(row["session_id"] == alpha["id"] for row in rows)


def test_session_messages_unknown_session_returns_404(client: TestClient) -> None:
    response = client.get("/sessions/999/messages", headers=AUTH)
    assert response.status_code == 404


def test_session_messages_respects_limit(client: TestClient, db_path: Path) -> None:
    session = client.post("/sessions", headers=AUTH).json()
    for index in range(4):
        save_message("user", f"m{index}", db_path=db_path, session_id=session["id"])
    rows = client.get(
        f"/sessions/{session['id']}/messages?limit=2", headers=AUTH
    ).json()
    assert [row["content"] for row in rows] == ["m2", "m3"]


def test_session_messages_rejects_out_of_range_limit(client: TestClient) -> None:
    session = client.post("/sessions", headers=AUTH).json()
    response = client.get(f"/sessions/{session['id']}/messages?limit=0", headers=AUTH)
    assert response.status_code == 422


def test_chat_stream_with_unknown_session_returns_404(client: TestClient) -> None:
    response = client.post(
        "/chat/stream",
        json={"message": "hi", "session_id": 999},
        headers=AUTH,
    )
    assert response.status_code == 404
    assert client.get("/chat/history", headers=AUTH).json() == []


def test_chat_stream_saves_into_requested_session(client: TestClient) -> None:
    session = client.post("/sessions", json={"title": "Chat"}, headers=AUTH).json()
    response = client.post(
        "/chat/stream",
        json={"message": "hello there", "session_id": session["id"]},
        headers=AUTH,
    )
    events = list(iter_sse(response.text.splitlines()))
    assert events[-1] == ("status", '{"message":"done"}')

    scoped = client.get(
        f"/sessions/{session['id']}/messages", headers=AUTH
    ).json()
    assert [(row["role"], row["content"]) for row in scoped] == [
        ("user", "hello there"),
        ("assistant", "Hi"),
    ]
    titled = client.get("/sessions", headers=AUTH).json()[0]
    assert titled["title"] == "hello there"


def test_chat_history_filters_by_session_id(client: TestClient) -> None:
    alpha = client.post("/sessions", json={"title": "Alpha"}, headers=AUTH).json()
    beta = client.post("/sessions", json={"title": "Beta"}, headers=AUTH).json()
    client.post(
        "/chat/stream",
        json={"message": "alpha msg", "session_id": alpha["id"]},
        headers=AUTH,
    )
    client.post(
        "/chat/stream",
        json={"message": "beta msg", "session_id": beta["id"]},
        headers=AUTH,
    )

    rows = client.get(
        f"/chat/history?session_id={beta['id']}", headers=AUTH
    ).json()
    assert [row["content"] for row in rows] == ["beta msg", "Hi"]
    unscoped = client.get("/chat/history", headers=AUTH).json()
    assert len(unscoped) == 4


def test_chat_history_unknown_session_returns_404(client: TestClient) -> None:
    response = client.get("/chat/history?session_id=999", headers=AUTH)
    assert response.status_code == 404


def test_chat_without_session_keeps_unscoped_behavior(client: TestClient) -> None:
    response = client.post("/chat/stream", json={"message": "loose"}, headers=AUTH)
    assert response.status_code == 200
    rows = client.get("/chat/history", headers=AUTH).json()
    assert [row["session_id"] for row in rows] == [None, None]


def test_delete_session_removes_it_and_its_messages(
    client: TestClient, db_path: Path
) -> None:
    doomed = client.post("/sessions", json={"title": "Doomed"}, headers=AUTH).json()
    keeper = client.post("/sessions", json={"title": "Keeper"}, headers=AUTH).json()
    client.post(
        "/chat/stream",
        json={"message": "bye", "session_id": doomed["id"]},
        headers=AUTH,
    )
    save_message("user", "stay", db_path=db_path, session_id=keeper["id"])

    response = client.delete(f"/sessions/{doomed['id']}", headers=AUTH)
    assert response.status_code == 204
    assert response.content == b""

    remaining = [row["id"] for row in client.get("/sessions", headers=AUTH).json()]
    assert remaining == [keeper["id"]]
    assert client.get(f"/sessions/{doomed['id']}/messages", headers=AUTH).status_code == 404
    assert get_history(db_path=db_path, session_id=doomed["id"]) == []
    assert [row["content"] for row in get_history(db_path=db_path)] == ["stay"]


def test_delete_session_twice_returns_404_the_second_time(client: TestClient) -> None:
    session = client.post("/sessions", headers=AUTH).json()
    assert client.delete(f"/sessions/{session['id']}", headers=AUTH).status_code == 204
    assert client.delete(f"/sessions/{session['id']}", headers=AUTH).status_code == 404


def test_delete_unknown_session_returns_404(client: TestClient) -> None:
    response = client.delete("/sessions/999", headers=AUTH)
    assert response.status_code == 404


def test_delete_session_requires_bearer_token(client: TestClient) -> None:
    session = client.post("/sessions", headers=AUTH).json()
    assert client.delete(f"/sessions/{session['id']}").status_code == 401
    wrong = client.delete(
        f"/sessions/{session['id']}", headers={"Authorization": "Bearer wrong"}
    )
    assert wrong.status_code == 401
    assert len(client.get("/sessions", headers=AUTH).json()) == 1


def test_delete_preflight_allows_browser_delete_with_auth(client: TestClient) -> None:
    # Regression: CORS_METHODS lacked DELETE, so the browser refused the delete before it was sent.
    response = client.options(
        "/sessions/1",
        headers={
            "Origin": UI_ORIGIN,
            "Access-Control-Request-Method": "DELETE",
            "Access-Control-Request-Headers": "authorization",
        },
    )
    assert response.status_code == 200
    assert "DELETE" in response.headers["access-control-allow-methods"]
    assert "authorization" in response.headers["access-control-allow-headers"].lower()
