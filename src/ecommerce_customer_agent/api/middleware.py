"""ASGI middleware for request trace_id propagation and masked HTTP logging."""

from __future__ import annotations

import time
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ecommerce_customer_agent.observability.context import (
    generate_trace_id,
    reset_trace_id,
    sanitize_incoming_trace_id,
    set_trace_id,
)
from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.observability.masking import mask_text

logger = get_logger(__name__)

TRACE_HEADER_NAME = b"x-trace-id"


def _extract_header(scope: Scope, target_name: bytes) -> str | None:
    headers: list[tuple[bytes, bytes]] = scope.get("headers", [])
    for name, value in headers:
        if name.lower() == target_name:
            return value.decode("latin-1", errors="ignore")
    return None


class TraceAndLoggingMiddleware:
    """Attach a trace_id to every HTTP request and emit masked access logs."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = _extract_header(scope, TRACE_HEADER_NAME)
        trace_id = sanitize_incoming_trace_id(incoming) or generate_trace_id()
        token = set_trace_id(trace_id)
        start = time.perf_counter()
        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                raw_headers: list[tuple[bytes, bytes]] = list(message.get("headers", []))
                raw_headers = [(k, v) for k, v in raw_headers if k.lower() != TRACE_HEADER_NAME]
                raw_headers.append((TRACE_HEADER_NAME, trace_id.encode("ascii")))
                message["headers"] = raw_headers
            await send(message)

        method = str(scope.get("method", ""))
        path = str(scope.get("path", ""))
        raw_query = scope.get("query_string", b"")
        query_str = (
            raw_query.decode("latin-1", errors="ignore") if isinstance(raw_query, bytes) else ""
        )

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            logger.exception(
                "http_request_failed",
                method=method,
                path=mask_text(path),
                query=mask_text(query_str),
                status_code=500,
                duration_ms=duration_ms,
                trace_id=trace_id,
            )
            raise
        else:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            log_fields: dict[str, Any] = {
                "method": method,
                "path": mask_text(path),
                "status_code": status_code,
                "duration_ms": duration_ms,
                "trace_id": trace_id,
            }
            if query_str:
                log_fields["query"] = mask_text(query_str)
            logger.info("http_request_completed", **log_fields)
        finally:
            reset_trace_id(token)
