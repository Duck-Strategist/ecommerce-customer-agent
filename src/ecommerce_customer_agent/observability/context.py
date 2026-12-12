"""Request-scoped trace_id context helpers."""

from __future__ import annotations

import re
import uuid
from contextvars import ContextVar, Token

_TRACE_ID_VAR: ContextVar[str | None] = ContextVar("trace_id", default=None)
_SAFE_TRACE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def generate_trace_id() -> str:
    """Generate a new opaque request trace identifier."""
    return f"tr_{uuid.uuid4().hex}"


def sanitize_incoming_trace_id(candidate: str | None) -> str | None:
    """Accept an incoming trace header only if it matches a safe identifier pattern."""
    if not candidate:
        return None
    stripped = candidate.strip()
    if _SAFE_TRACE_ID_RE.match(stripped):
        return stripped
    return None


def get_trace_id() -> str | None:
    """Return the active trace_id for the current async/thread context."""
    return _TRACE_ID_VAR.get()


def set_trace_id(trace_id: str) -> Token[str | None]:
    """Bind a trace_id to the current context and return the reset token."""
    return _TRACE_ID_VAR.set(trace_id)


def reset_trace_id(token: Token[str | None]) -> None:
    """Restore the previous trace_id context value."""
    _TRACE_ID_VAR.reset(token)
