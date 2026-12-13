"""Strongly isolated knowledge retrieval tool (SPEC §3.3, §4.1, §4.2, §8.1)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.observability.logging import get_logger
from ecommerce_customer_agent.observability.masking import mask_text, mask_value
from ecommerce_customer_agent.rag.filters import (
    DocType,
    normalize_product_model,
    validate_as_of,
)
from ecommerce_customer_agent.rag.retriever import (
    NO_EVIDENCE_MESSAGE,
    HybridKnowledgeRetriever,
    RetrievalUnavailableError,
)
from ecommerce_customer_agent.tools.schemas import ToolResult

logger = get_logger(__name__)

_FORBIDDEN_IDENTITY_KEYS: frozenset[str] = frozenset(
    {
        "user_id",
        "role",
        "scope",
        "principal",
        "thread_id",
        "conversation_id",
        "actor_id",
        "actor_type",
    }
)

_FORBIDDEN_FILTER_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "as_of",
        "filter",
        "filters",
        "status",
        "effective_from",
        "effective_to",
        "doc_type",
        "policy_only",
        "collection_name",
        "rerank_score_threshold",
        "threshold",
        "top_k",
    }
)


class SearchKnowledgeBaseInput(BaseModel):
    """Strict model-facing input schema for ``search_knowledge_base``."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=256,
        description=(
            "Customer technical question, error code, product usage query, "
            "or after-sales/warranty policy question."
        ),
    )
    product_model: str | None = Field(
        default=None,
        max_length=64,
        description=(
            "Optional 3C product model code when the question targets a specific device "
            "(e.g. 'NOVA-X1-PRO', 'SONIC-BUDS-2-LITE'). Omit for general/policy questions."
        ),
    )

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("query must not be blank")
        return stripped

    @field_validator("product_model")
    @classmethod
    def _validate_product_model(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("product_model must not be blank when provided")
        return normalize_product_model(stripped)


def _precheck_knowledge_tool_call(
    *,
    tool_name: str,
    raw_arguments: Any,
    principal: Principal,
) -> ToolResult | None:
    """Enforce role, forged-identity, and forged-filter rejection BEFORE retrieval runs."""
    if principal.role != "customer":
        logger.warning(
            "knowledge_tool_rejected_role",
            tool_name=tool_name,
            actor_id=principal.user_id,
            actor_role=principal.role,
        )
        return ToolResult(
            ok=False,
            error_code="forbidden_role",
            summary="当前身份无权调用知识库检索工具。",
            data=None,
        )

    if not isinstance(raw_arguments, dict):
        return ToolResult(
            ok=False,
            error_code="invalid_arguments",
            summary="工具入参格式无效，请提供合法的参数对象。",
            data=None,
        )

    forged_identity = _FORBIDDEN_IDENTITY_KEYS.intersection(raw_arguments.keys())
    if forged_identity:
        logger.warning(
            "knowledge_tool_rejected_forged_identity",
            tool_name=tool_name,
            actor_id=principal.user_id,
            forged_fields=sorted(forged_identity),
        )
        return ToolResult(
            ok=False,
            error_code="forged_identity_argument",
            summary="工具入参包含禁止的身份或会话控制字段，已拒绝执行。",
            data=None,
        )

    forged_filter = _FORBIDDEN_FILTER_OVERRIDE_KEYS.intersection(raw_arguments.keys())
    if forged_filter:
        logger.warning(
            "knowledge_tool_rejected_forged_filter",
            tool_name=tool_name,
            actor_id=principal.user_id,
            forged_fields=sorted(forged_filter),
        )
        return ToolResult(
            ok=False,
            error_code="forged_filter_argument",
            summary="工具入参包含禁止的时间或检索过滤覆盖字段，已拒绝执行。",
            data=None,
        )

    return None


def _sanitize_tool_result(result: ToolResult) -> ToolResult:
    """Pass tool summaries and structured payloads through the unified PII/secret pipeline."""
    sanitized_data = mask_value(result.data) if result.data is not None else None
    return ToolResult(
        ok=result.ok,
        error_code=result.error_code,
        summary=mask_text(result.summary),
        data=sanitized_data,
    )


async def search_knowledge_base(
    raw_arguments: dict[str, Any],
    *,
    principal: Principal,
    retriever: HybridKnowledgeRetriever,
    as_of: int,
    target_model: str | None = None,
    doc_type: DocType | None = None,
    policy_only: bool = False,
) -> ToolResult:
    """Search published 3C product manuals, FAQs, and policies via filtered Hybrid RAG.

    Args:
        raw_arguments: LLM-emitted arguments. Only ``query`` and optional
            ``product_model`` are accepted; identity, session, time (``as_of``),
            and filter override fields are strictly rejected before retrieval runs.
        principal: Server-verified caller identity injected via trusted context.
        retriever: Qdrant Native Hybrid + Rerank retriever instance.
        as_of: Server-fixed UTC epoch second for version/validity filtering.
        target_model: Optional server-enforced product model scope (overrides
            model-supplied ``product_model`` when set).
        doc_type: Optional server-enforced document type filter.
        policy_only: When True, restricts retrieval to ``doc_type == "policy"``.

    Returns:
        Structured ``ToolResult``:
        - Normal hit: ``ok=True``, ``error_code=None``, ``data`` carries validated
          ``evidence`` and sanitized calibration records.
        - Normal zero-hit: ``ok=True``, ``error_code="no_evidence"``,
          ``summary=NO_EVIDENCE_MESSAGE`` (SPEC §4.2), ``data["status"] == "no_evidence"``.
        - Technical failure: ``ok=False``, ``error_code`` in
          ``{"retrieval_unavailable", "rerank_unavailable"}``, ``data=None``.
    """
    rejected = _precheck_knowledge_tool_call(
        tool_name="search_knowledge_base",
        raw_arguments=raw_arguments,
        principal=principal,
    )
    if rejected is not None:
        return rejected

    try:
        parsed = SearchKnowledgeBaseInput.model_validate(raw_arguments)
    except ValidationError:
        return ToolResult(
            ok=False,
            error_code="invalid_arguments",
            summary="知识库检索参数格式无效，请提供有效的查询内容。",
            data=None,
        )

    try:
        fixed_as_of = validate_as_of(as_of)
    except ValueError:
        logger.error(
            "tool_search_knowledge_base_invalid_server_as_of",
            actor_id=principal.user_id,
        )
        return ToolResult(
            ok=False,
            error_code="retrieval_unavailable",
            summary="知识库检索服务参数配置异常，请稍后重试。",
            data=None,
        )

    effective_model = target_model if target_model is not None else parsed.product_model

    try:
        retrieval = await retriever.retrieve(
            parsed.query,
            as_of=fixed_as_of,
            target_model=effective_model,
            doc_type=doc_type,
            policy_only=policy_only,
        )
    except RetrievalUnavailableError as exc:
        logger.warning(
            "tool_search_knowledge_base_unavailable",
            actor_id=principal.user_id,
            query=mask_text(parsed.query),
            error_code=exc.code,
            detail=mask_text(str(exc)),
        )
        if exc.code == "rerank_unavailable":
            return _sanitize_tool_result(
                ToolResult(
                    ok=False,
                    error_code="rerank_unavailable",
                    summary="知识库精排服务暂时不可用，请稍后重试或转人工客服。",
                    data=None,
                )
            )
        return _sanitize_tool_result(
            ToolResult(
                ok=False,
                error_code="retrieval_unavailable",
                summary="知识库检索服务暂时不可用，请稍后重试或转人工客服。",
                data=None,
            )
        )
    except Exception as exc:
        logger.exception(
            "tool_search_knowledge_base_unexpected_error",
            actor_id=principal.user_id,
            query=mask_text(parsed.query),
            error_type=type(exc).__name__,
            detail=mask_text(str(exc)),
        )
        return _sanitize_tool_result(
            ToolResult(
                ok=False,
                error_code="retrieval_unavailable",
                summary="知识库检索服务暂时不可用，请稍后重试或转人工客服。",
                data=None,
            )
        )

    if retrieval.status == "no_evidence":
        return _sanitize_tool_result(
            ToolResult(
                ok=True,
                error_code="no_evidence",
                summary=NO_EVIDENCE_MESSAGE,
                data=retrieval.model_dump(mode="json"),
            )
        )

    return _sanitize_tool_result(
        ToolResult(
            ok=True,
            error_code=None,
            summary=(
                f"已从当前有效知识库检索到 {len(retrieval.evidence)} 条匹配依据"
                f"（as_of={retrieval.as_of}）。"
            ),
            data=retrieval.model_dump(mode="json"),
        )
    )


__all__ = [
    "SearchKnowledgeBaseInput",
    "search_knowledge_base",
]
