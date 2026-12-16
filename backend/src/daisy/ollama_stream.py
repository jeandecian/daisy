"""Ollama chat streaming: relays Ollama's JSON lines as SSE events and records token usage.

Moved out of main.py so the transport routes stay separate from the streaming logic.
Prior session turns are sent to the model through a FIFO sliding window sized to num_ctx.
"""

import json
import math
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Final

import httpx

from daisy.db import save_message
from daisy.schema import (
    DEFAULT_NUM_CTX,
    ChatRequest,
    UsageData,
    error_event,
    status_event,
    token_event,
    usage_event,
)

OLLAMA_CHAT_URL: Final[str] = "http://127.0.0.1:11434/api/chat"
OLLAMA_TIMEOUT: Final[httpx.Timeout] = httpx.Timeout(10.0, read=300.0)
MAX_ERROR_BODY_CHARS: Final[int] = 500
NANOSECONDS_PER_MILLISECOND: Final[float] = 1_000_000.0
PERCENT: Final[float] = 100.0
USAGE_PERCENT_DECIMALS: Final[int] = 2
# Rough token estimate for the window; Ollama's own tokenizer is not run here.
CHARS_PER_TOKEN: Final[int] = 4
MESSAGE_OVERHEAD_TOKENS: Final[int] = 4
# Share of the window kept free for the reply, so history cannot fill it completely.
REPLY_RESERVE_DIVISOR: Final[int] = 4
# Most recent stored rows read per turn; the window then evicts from these.
CONTEXT_HISTORY_LIMIT: Final[int] = 200

# Instructs the model to emit file changes as daisy-proposal fences, which the frontend
# stages in the artifacts panel for human approval. Nothing is written by the model itself.
SYSTEM_PROMPT: Final[str] = """You are Daisy, a local coding assistant.

When your reply creates or modifies a file, including an extension under extensions/, put the complete proposed file content in a fenced block opened exactly like this:

```daisy-proposal path=<workspace-relative path>
<complete file content>
```

Rules:
- Use a workspace-relative path such as extensions/my_tool.py. Never use an absolute path or a ".." segment.
- Give the full file content, not a diff or a fragment.
- Before the block, briefly explain what the proposal does and why.
- Never say the file has been written or applied. The user reviews and approves every proposal in the artifacts panel.
- Use this fence only for real file changes. For illustrative snippets, use an ordinary code fence."""


def _count(value: object) -> int | None:
    """Return value as a non-negative int, rejecting bools and non-integers."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def build_usage(
    chunk: dict[str, Any], num_ctx: int, history_messages: int = 0
) -> UsageData | None:
    """Derive token usage from Ollama's final `done: true` chunk.

    Returns None when Ollama did not report both token counts. The context percentage is
    this turn's total tokens divided by the context window the request asked for.
    history_messages is how many prior messages were kept in the window for this request.
    """
    prompt_tokens = _count(chunk.get("prompt_eval_count"))
    completion_tokens = _count(chunk.get("eval_count"))
    if prompt_tokens is None or completion_tokens is None:
        return None
    eval_ns = _count(chunk.get("eval_duration"))
    total_tokens = prompt_tokens + completion_tokens
    return UsageData(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        eval_duration_ms=(
            None if eval_ns is None else eval_ns / NANOSECONDS_PER_MILLISECOND
        ),
        context_window_size=num_ctx,
        context_usage_percent=round(
            total_tokens / num_ctx * PERCENT, USAGE_PERCENT_DECIMALS
        ),
        history_messages=history_messages,
    )


def estimate_tokens(text: str) -> int:
    """Estimate a token count from character length."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def prior_messages(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Keep stored user and assistant rows as Ollama chat messages, in chronological order."""
    return [
        {"role": str(row["role"]), "content": str(row["content"])}
        for row in rows
        if row["role"] in ("user", "assistant")
    ]


def window_budget(num_ctx: int, fixed_text: str) -> int:
    """Tokens available for prior history: the window, less the reply reserve and fixed text.

    fixed_text is the system prompt plus the current user message, which always go in.
    """
    return num_ctx - num_ctx // REPLY_RESERVE_DIVISOR - estimate_tokens(fixed_text)


def select_history(
    history: list[dict[str, str]], num_ctx: int, fixed_text: str
) -> list[dict[str, str]]:
    """Apply a strict FIFO sliding window: evict the oldest messages until the rest fit.

    Walks from the newest message toward the oldest and keeps each one while its cost still
    fits the remaining budget. The walk stops at the first message that does not fit, so
    everything older is evicted and the kept messages are one contiguous run ending at the
    latest turn. A single oversized message therefore evicts only itself and the older
    messages, never the newer ones, because it is older than them. If even the newest message
    does not fit, nothing is kept.
    """
    budget = window_budget(num_ctx, fixed_text)
    selected: list[dict[str, str]] = []
    for message in reversed(history):
        cost = estimate_tokens(message["content"]) + MESSAGE_OVERHEAD_TOKENS
        if cost > budget:
            break
        budget -= cost
        selected.append(message)
    selected.reverse()
    return selected


async def stream_ollama_chat(
    request: ChatRequest,
    transport: httpx.AsyncBaseTransport | None,
    db_path: Path | None = None,
    session_id: int | None = None,
    history: list[dict[str, str]] | None = None,
) -> AsyncIterator[dict[str, str]]:
    """Relay Ollama's streamed chat JSON lines as strict SSE events.

    The payload is the system prompt, then the prior messages kept by the FIFO window, then the
    current user message. ``history`` must be read before the current message is saved, so the
    message is not sent twice. On successful completion the assistant text and any token counts
    are persisted, into ``session_id`` when one was given, and a `usage` event is emitted before
    the final `done` status when counts were reported.
    """
    yield status_event("connecting")
    num_ctx = request.num_ctx if request.num_ctx is not None else DEFAULT_NUM_CTX
    prior = select_history(history or [], num_ctx, SYSTEM_PROMPT + request.message)
    payload = {
        "model": request.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            *prior,
            {"role": "user", "content": request.message},
        ],
        "stream": True,
        "options": {"num_ctx": num_ctx},
    }
    parts: list[str] = []
    usage: UsageData | None = None
    try:
        async with (
            httpx.AsyncClient(transport=transport, timeout=OLLAMA_TIMEOUT) as client,
            client.stream("POST", OLLAMA_CHAT_URL, json=payload) as response,
        ):
            if response.status_code != 200:
                body = (await response.aread()).decode(errors="replace")
                body = body[:MAX_ERROR_BODY_CHARS]
                yield error_event(
                    f"Ollama returned HTTP {response.status_code}: {body}"
                )
                return
            yield status_event("streaming")
            finished = False
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    yield error_event("Ollama sent invalid JSON")
                    return
                if not isinstance(chunk, dict):
                    yield error_event("Ollama sent an unexpected payload")
                    return
                if "error" in chunk:
                    yield error_event(f"Ollama error: {chunk['error']}")
                    return
                message = chunk.get("message")
                content = message.get("content") if isinstance(message, dict) else None
                if isinstance(content, str) and content:
                    parts.append(content)
                    yield token_event(content)
                if chunk.get("done") is True:
                    finished = True
                    usage = build_usage(chunk, num_ctx, len(prior))
                    break
            if finished:
                save_message(
                    "assistant",
                    "".join(parts),
                    model=request.model,
                    db_path=db_path,
                    session_id=session_id,
                    prompt_tokens=None if usage is None else usage.prompt_tokens,
                    completion_tokens=None if usage is None else usage.completion_tokens,
                    eval_duration_ms=None if usage is None else usage.eval_duration_ms,
                )
                if usage is not None:
                    yield usage_event(usage)
                yield status_event("done")
            else:
                yield error_event("Ollama stream ended before completion")
    except httpx.ConnectError:
        yield error_event("Could not connect to Ollama at 127.0.0.1:11434")
    except httpx.HTTPError as exc:
        yield error_event(f"Ollama request failed: {type(exc).__name__}")
