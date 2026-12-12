"""Shared structured return contract for all Agent tools."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ToolResult(BaseModel):
    """Structured tool return contract (never exposes raw exception tracebacks)."""

    ok: bool
    error_code: str | None = None
    summary: str
    data: dict[str, Any] | None = None
