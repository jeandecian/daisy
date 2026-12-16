"""Session routes: list, create, read, and delete chat sessions.

The routes are plain ``def`` so FastAPI runs their SQLite calls in its worker threadpool.
"""

from pathlib import Path
from typing import Final

from fastapi import APIRouter, HTTPException, Query

from daisy.db import (
    create_session,
    delete_session,
    get_history,
    get_session,
    list_sessions,
)
from daisy.schema import DEFAULT_SESSION_TITLE, Message, Session, SessionCreate

HISTORY_DEFAULT_LIMIT: Final[int] = 50
HISTORY_MAX_LIMIT: Final[int] = 500
UNKNOWN_SESSION_DETAIL: Final[str] = "unknown session"


def build_sessions_router(db_path: Path) -> APIRouter:
    """Return the sessions router bound to one SQLite database file."""
    router = APIRouter(prefix="/sessions", tags=["sessions"])

    @router.get("", response_model=list[Session])
    def list_all_sessions() -> list[dict[str, object]]:
        return list_sessions(db_path=db_path)

    @router.post("", response_model=Session, status_code=201)
    def create_new_session(body: SessionCreate | None = None) -> dict[str, object]:
        title = body.title if body is not None else DEFAULT_SESSION_TITLE
        return create_session(title=title, db_path=db_path)

    @router.get("/{session_id}/messages", response_model=list[Message])
    def session_messages(
        session_id: int,
        limit: int = Query(HISTORY_DEFAULT_LIMIT, ge=1, le=HISTORY_MAX_LIMIT),
    ) -> list[dict[str, object]]:
        if get_session(session_id, db_path=db_path) is None:
            raise HTTPException(status_code=404, detail=UNKNOWN_SESSION_DETAIL)
        return get_history(limit=limit, db_path=db_path, session_id=session_id)

    @router.delete("/{session_id}", status_code=204)
    def delete_one_session(session_id: int) -> None:
        if not delete_session(session_id, db_path=db_path):
            raise HTTPException(status_code=404, detail=UNKNOWN_SESSION_DETAIL)

    return router
