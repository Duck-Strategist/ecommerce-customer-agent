"""Strict rerank wrapper with index-safe mapping, threshold filtering, and Top-K truncation.

Implements SPEC §4.2 & M2 PR-05:
- Maps every rerank result strictly back to its original candidate index to prevent
  chunk misattribution after reordering.
- Filters by ``score >= score_threshold`` and truncates to ``top_k`` (default 4).
- Rejects malformed, duplicate, or out-of-bounds indices, non-finite scores,
  timeouts, and provider failures by raising ``RerankUnavailableError``.
- NEVER falls back to un-reranked coarse RRF candidates as qualified evidence.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeGuard

from ecommerce_customer_agent.observability.masking import mask_text
from ecommerce_customer_agent.rag.providers import (
    RAGProviderError,
    RAGProviderResponseError,
    RAGProviderTimeoutError,
    RerankProvider,
    RerankResult,
)

DEFAULT_RERANK_TOP_K = 4


def _is_exact_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


class RerankUnavailableError(RuntimeError):
    """Raised when reranking fails technically (timeout, provider error, or invalid response)."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "rerank_unavailable",
        provider: str | None = None,
    ) -> None:
        super().__init__(mask_text(message))
        self.code = code
        self.provider = provider


@dataclass(frozen=True, slots=True)
class RankedCandidate[T]:
    """A candidate paired with its validated original index and rerank score."""

    item: T
    original_index: int
    score: float


@dataclass(frozen=True, slots=True)
class RerankOutcome[T]:
    """Structured rerank outcome separating qualified Top-K from all validated scores."""

    qualified: tuple[RankedCandidate[T], ...]
    all_scored: tuple[RankedCandidate[T], ...]
    threshold: float
    top_k: int
    provider_name: str
    model_name: str


class KnowledgeReranker:
    """Strict wrapper around ``RerankProvider`` enforcing index safety and thresholds."""

    def __init__(
        self,
        provider: RerankProvider,
        *,
        score_threshold: float = 0.35,
        top_k: int = DEFAULT_RERANK_TOP_K,
    ) -> None:
        if not _is_finite_number(score_threshold):
            raise ValueError("score_threshold must be a finite number")
        if not _is_exact_int(top_k) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        self._provider = provider
        self._score_threshold = float(score_threshold)
        self._top_k = top_k

    @property
    def provider(self) -> RerankProvider:
        return self._provider

    @property
    def score_threshold(self) -> float:
        return self._score_threshold

    @property
    def top_k(self) -> int:
        return self._top_k

    async def rerank[T](
        self,
        query: str,
        candidates: Sequence[T],
        *,
        text_fn: Callable[[T], str],
    ) -> RerankOutcome[T]:
        """Rerank ``candidates`` against ``query``, strictly mapping original indices.

        Raises:
            ValueError: If ``query`` is blank.
            RerankUnavailableError: On provider timeout, transport/HTTP error, or
                malformed/duplicate/out-of-bounds rerank indices or non-finite scores.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be empty")

        if not candidates:
            return RerankOutcome(
                qualified=(),
                all_scored=(),
                threshold=self._score_threshold,
                top_k=self._top_k,
                provider_name=self._provider.provider_name,
                model_name=self._provider.model_name,
            )

        documents = [text_fn(candidate) for candidate in candidates]
        try:
            raw_results = await self._provider.rerank(
                query,
                documents,
                top_n=len(documents),
            )
        except RAGProviderTimeoutError as exc:
            raise RerankUnavailableError(
                f"Rerank provider timed out: {exc}",
                code="rerank_timeout",
                provider=self._provider.provider_name,
            ) from None
        except RAGProviderResponseError as exc:
            raise RerankUnavailableError(
                f"Rerank provider returned invalid response: {exc}",
                code="rerank_invalid_response",
                provider=self._provider.provider_name,
            ) from None
        except RAGProviderError as exc:
            raise RerankUnavailableError(
                f"Rerank provider error: {exc}",
                code="rerank_unavailable",
                provider=self._provider.provider_name,
            ) from None
        except Exception as exc:
            raise RerankUnavailableError(
                f"Unexpected rerank failure ({type(exc).__name__}): {exc}",
                code="rerank_unavailable",
                provider=self._provider.provider_name,
            ) from None

        validated = self._validate_and_map(raw_results, candidates)
        qualified = tuple(ranked for ranked in validated if ranked.score >= self._score_threshold)[
            : self._top_k
        ]

        return RerankOutcome(
            qualified=qualified,
            all_scored=validated,
            threshold=self._score_threshold,
            top_k=self._top_k,
            provider_name=self._provider.provider_name,
            model_name=self._provider.model_name,
        )

    def _validate_and_map[T](
        self,
        raw_results: Any,
        candidates: Sequence[T],
    ) -> tuple[RankedCandidate[T], ...]:
        """Validate every rerank entry and map back to the original candidate index."""
        if not isinstance(raw_results, Sequence) or isinstance(raw_results, str | bytes):
            raise RerankUnavailableError(
                "Rerank provider returned a non-sequence result",
                code="rerank_invalid_response",
                provider=self._provider.provider_name,
            )

        candidate_count = len(candidates)
        if len(raw_results) > candidate_count:
            raise RerankUnavailableError(
                f"Rerank provider returned {len(raw_results)} results "
                f"for {candidate_count} candidates",
                code="rerank_invalid_response",
                provider=self._provider.provider_name,
            )

        seen_indices: set[int] = set()
        mapped: list[RankedCandidate[T]] = []

        for entry in raw_results:
            if not isinstance(entry, RerankResult):
                raise RerankUnavailableError(
                    f"Rerank provider returned invalid result entry type: {type(entry).__name__}",
                    code="rerank_invalid_response",
                    provider=self._provider.provider_name,
                )
            idx = entry.index
            if not _is_exact_int(idx) or idx < 0 or idx >= candidate_count:
                raise RerankUnavailableError(
                    f"Rerank result index out of bounds: {idx!r} (candidates={candidate_count})",
                    code="rerank_invalid_response",
                    provider=self._provider.provider_name,
                )
            if idx in seen_indices:
                raise RerankUnavailableError(
                    f"Duplicate rerank result index: {idx}",
                    code="rerank_invalid_response",
                    provider=self._provider.provider_name,
                )
            seen_indices.add(idx)

            score = entry.score
            if not _is_finite_number(score):
                raise RerankUnavailableError(
                    f"Non-finite or invalid rerank score at index {idx}: {score!r}",
                    code="rerank_invalid_response",
                    provider=self._provider.provider_name,
                )

            mapped.append(
                RankedCandidate(
                    item=candidates[idx],
                    original_index=idx,
                    score=float(score),
                )
            )

        # Deterministic descending score order with original_index tie-breaker.
        mapped.sort(key=lambda item: (-item.score, item.original_index))
        return tuple(mapped)


__all__ = [
    "DEFAULT_RERANK_TOP_K",
    "KnowledgeReranker",
    "RankedCandidate",
    "RerankOutcome",
    "RerankUnavailableError",
]
