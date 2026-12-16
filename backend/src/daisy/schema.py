"""Request, persistence, and strict SSE event schemas for the chat endpoints."""

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DEFAULT_MODEL: Final[str] = "qwen2.5-coder:7b"
DEFAULT_NUM_CTX: Final[int] = 4096
MIN_NUM_CTX: Final[int] = 512
DEFAULT_SESSION_TITLE: Final[str] = "New chat"
MAX_SESSION_TITLE_CHARS: Final[int] = 200

ChatEventName = Literal["token", "status", "error", "usage"]


class ChatRequest(BaseModel):
    """Body accepted by POST /chat/stream."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1)
    model: str = DEFAULT_MODEL
    session_id: int | None = Field(default=None, ge=1)
    num_ctx: int | None = Field(default=None, ge=MIN_NUM_CTX)

    @field_validator("message")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message must not be blank")
        return value


class Message(BaseModel):
    """A persisted chat message returned by GET /chat/history.

    Token fields are set only on assistant messages whose stream reported counts.
    is_pinned is 0 or 1, matching the database column (SQLite has no boolean type).
    """

    model_config = ConfigDict(extra="forbid")

    id: int
    role: str
    content: str
    model: str | None = None
    created_at: str
    session_id: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    eval_duration_ms: float | None = None
    is_pinned: Literal[0, 1] = 0


class SquashedTheme(BaseModel):
    """A theme's refined prompt, stored in the squashed_themes table.

    last_updated is an ISO 8601 timestamp string, as written by the database layer.
    """

    model_config = ConfigDict(extra="forbid")

    id: int
    theme_name: str
    refined_prompt: str | None = None
    last_updated: str | None = None


class Session(BaseModel):
    """A chat session returned by the sessions endpoints."""

    model_config = ConfigDict(extra="forbid")

    id: int
    title: str
    created_at: str
    updated_at: str


class SessionCreate(BaseModel):
    """Body accepted by POST /sessions. The title defaults to a generic label."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(default=DEFAULT_SESSION_TITLE, max_length=MAX_SESSION_TITLE_CHARS)

    @field_validator("title")
    @classmethod
    def _title_not_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("title must not be blank")
        return stripped


class TokenData(BaseModel):
    """Payload of a `token` event: a fragment of generated text."""

    model_config = ConfigDict(extra="forbid")

    content: str


class StatusData(BaseModel):
    """Payload of a `status` event: a progress notice."""

    model_config = ConfigDict(extra="forbid")

    message: str


class ErrorData(BaseModel):
    """Payload of an `error` event: a terminal failure description."""

    model_config = ConfigDict(extra="forbid")

    message: str


class UsageData(BaseModel):
    """Payload of a `usage` event: token counts for one completed assistant turn.

    context_usage_percent is this turn's total tokens as a share of context_window_size.
    history_messages is how many prior session messages were sent with the request. They are
    the newest ones, so the older messages before them are outside the model's context.
    """

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    eval_duration_ms: float | None = Field(default=None, ge=0)
    context_window_size: int = Field(gt=0)
    context_usage_percent: float = Field(ge=0)
    history_messages: int = Field(default=0, ge=0)


def _encode(name: ChatEventName, data: BaseModel) -> dict[str, str]:
    return {"event": name, "data": data.model_dump_json()}


def token_event(content: str) -> dict[str, str]:
    """Build a `token` SSE event."""
    return _encode("token", TokenData(content=content))


def status_event(message: str) -> dict[str, str]:
    """Build a `status` SSE event."""
    return _encode("status", StatusData(message=message))


def error_event(message: str) -> dict[str, str]:
    """Build an `error` SSE event."""
    return _encode("error", ErrorData(message=message))


def usage_event(usage: UsageData) -> dict[str, str]:
    """Build a `usage` SSE event."""
    return _encode("usage", usage)
