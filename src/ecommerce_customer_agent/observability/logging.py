"""Structured JSON logging powered by structlog with unified PII masking."""

from __future__ import annotations

import logging
import sys
from collections.abc import MutableMapping
from types import TracebackType
from typing import Any, TextIO

import structlog

from ecommerce_customer_agent.observability.context import get_trace_id
from ecommerce_customer_agent.observability.masking import (
    format_masked_exception,
    mask_value,
)

ExcInfoTuple = (
    tuple[type[BaseException], BaseException, TracebackType | None] | tuple[None, None, None]
)


def _inject_trace_id(
    _logger: Any,
    _method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    if "trace_id" not in event_dict or event_dict["trace_id"] is None:
        trace_id = get_trace_id()
        if trace_id is not None:
            event_dict["trace_id"] = trace_id
    return event_dict


def _coerce_exc_info(exc_info: Any) -> ExcInfoTuple | None:
    if exc_info is True:
        return sys.exc_info()
    if isinstance(exc_info, BaseException):
        return (type(exc_info), exc_info, exc_info.__traceback__)
    if isinstance(exc_info, tuple) and len(exc_info) == 3:
        return exc_info
    return None


def _mask_exception_processor(
    _logger: Any,
    _method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    exc_info = event_dict.pop("exc_info", None)
    if exc_info:
        coerced = _coerce_exc_info(exc_info)
        if coerced is not None:
            masked_tb = format_masked_exception(coerced)
            if masked_tb:
                event_dict["exception"] = masked_tb
    return event_dict


def _mask_event_dict(
    _logger: Any,
    _method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    for key in list(event_dict.keys()):
        event_dict[key] = mask_value(event_dict[key], key_hint=str(key))
    return event_dict


def configure_logging(log_level: str = "INFO", *, stream: TextIO | None = None) -> None:
    """Configure structlog and stdlib logging to emit masked JSON logs."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        _inject_trace_id,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        _mask_exception_processor,
        _mask_event_dict,
    ]

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.JSONRenderer(ensure_ascii=False),
        ],
    )

    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(level)

    # Route uvicorn loggers through root handler to guarantee masking
    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uv_logger = logging.getLogger(logger_name)
        uv_logger.handlers.clear()
        uv_logger.propagate = True


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a structlog BoundLogger."""
    return structlog.stdlib.get_logger(name)
