"""Dense embedding and rerank provider abstractions and DashScope adapters (SPEC §4.2)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeGuard, runtime_checkable

import httpx
from pydantic import SecretStr

from ecommerce_customer_agent.config import (
    DASHSCOPE_BASE_URL,
    EMBEDDING_MODEL,
    RERANK_MODEL,
    Settings,
    dashscope_base_url,
)
from ecommerce_customer_agent.observability.masking import REDACTED, mask_text

_MAX_ERROR_DETAIL_LEN = 300


def _sanitize_error_text(text: str, *, secrets: Sequence[str] = ()) -> str:
    """Scrub known secret literals and run the unified PII/secret masking pipeline."""
    cleaned = text
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, REDACTED)
    cleaned = mask_text(cleaned)
    if len(cleaned) > _MAX_ERROR_DETAIL_LEN:
        cleaned = cleaned[:_MAX_ERROR_DETAIL_LEN] + "..."
    return cleaned


def _is_exact_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


class RAGProviderError(RuntimeError):
    """Base domain exception for embedding/rerank providers with masked details."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        code: str = "provider_error",
        retryable: bool = False,
        secrets: Sequence[str] = (),
    ) -> None:
        safe_message = _sanitize_error_text(message, secrets=secrets)
        super().__init__(safe_message)
        self.provider = provider
        self.code = code
        self.retryable = retryable
        self.safe_detail = safe_message


class RAGProviderTimeoutError(RAGProviderError):
    """Raised when an upstream embedding or rerank request times out."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        secrets: Sequence[str] = (),
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            code="provider_timeout",
            retryable=True,
            secrets=secrets,
        )


class RAGProviderHTTPError(RAGProviderError):
    """Raised when an upstream embedding or rerank endpoint returns a non-2xx HTTP status."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int,
        secrets: Sequence[str] = (),
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            code="provider_http_error",
            retryable=status_code == 429 or status_code >= 500,
            secrets=secrets,
        )
        self.status_code = status_code


class RAGProviderResponseError(RAGProviderError):
    """Raised when an upstream response fails schema, dimension, index, or finiteness checks."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        secrets: Sequence[str] = (),
    ) -> None:
        super().__init__(
            message,
            provider=provider,
            code="provider_invalid_response",
            retryable=False,
            secrets=secrets,
        )


@dataclass(frozen=True, slots=True)
class RerankResult:
    """Single reranked candidate mapped back to its original input document index."""

    index: int
    score: float


@runtime_checkable
class DenseEmbeddingProvider(Protocol):
    """Abstract async dense embedding provider."""

    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    @property
    def vector_dim(self) -> int: ...

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class RerankProvider(Protocol):
    """Abstract async rerank provider."""

    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> list[RerankResult]: ...

    async def aclose(self) -> None: ...


class _DashScopeHTTPBase:
    """Shared async HTTP transport and safe error handling for DashScope APIs."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: SecretStr | str,
        timeout: float = 15.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        normalized_url = dashscope_base_url(base_url)
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self._base_url = normalized_url
        self._api_key = api_key if isinstance(api_key, SecretStr) else SecretStr(api_key)
        self._timeout = timeout
        self._owns_client = http_client is None
        self._client = (
            http_client
            if http_client is not None
            else httpx.AsyncClient(
                base_url=self._base_url,
                timeout=httpx.Timeout(self._timeout),
            )
        )

    @property
    def provider_name(self) -> str:
        return "dashscope"

    def _secret_values(self) -> tuple[str, ...]:
        raw = self._api_key.get_secret_value()
        return (raw,) if raw else ()

    def _auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }

    async def _post_json(self, path: str, payload: dict[str, Any]) -> Any:
        # The rerank API is a sibling of compatible-mode, not a chat subpath.
        origin = self._base_url.removesuffix("/compatible-mode/v1")
        url = f"{origin}{path}"
        secrets = self._secret_values()
        try:
            response = await self._client.post(
                url,
                json=payload,
                headers=self._auth_headers(),
                follow_redirects=False,
                timeout=self._timeout,
            )
        except httpx.TimeoutException:
            raise RAGProviderTimeoutError(
                f"DashScope request to {path} timed out",
                provider=self.provider_name,
                secrets=secrets,
            ) from None
        except httpx.HTTPError:
            raise RAGProviderError(
                f"DashScope transport error on {path}",
                provider=self.provider_name,
                code="provider_network_error",
                retryable=True,
                secrets=secrets,
            ) from None

        if response.status_code < 200 or response.status_code >= 300:
            raise RAGProviderHTTPError(
                f"DashScope {path} returned HTTP {response.status_code}",
                provider=self.provider_name,
                status_code=response.status_code,
                secrets=secrets,
            )

        try:
            return response.json()
        except ValueError:
            raise RAGProviderResponseError(
                f"DashScope {path} returned invalid JSON",
                provider=self.provider_name,
                secrets=secrets,
            ) from None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class DashScopeDenseEmbeddingProvider(_DashScopeHTTPBase):
    """DashScope text embedding adapter with batch-local index validation."""

    def __init__(
        self,
        *,
        base_url: str = DASHSCOPE_BASE_URL,
        api_key: SecretStr | str,
        model: str = EMBEDDING_MODEL,
        vector_dim: int = 1024,
        timeout: float = 15.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if model != EMBEDDING_MODEL or vector_dim != 1024:
            raise ValueError("Unexpected DashScope embedding model or dimension")
        super().__init__(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            http_client=http_client,
        )
        self._model = model.strip()
        self._vector_dim = vector_dim

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def vector_dim(self) -> int:
        return self._vector_dim

    def __repr__(self) -> str:
        return (
            f"DashScopeDenseEmbeddingProvider(model={self._model!r}, "
            f"vector_dim={self._vector_dim}, timeout={self._timeout})"
        )

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate dense embeddings preserving exact request-to-output index mapping."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 20):
            batch = list(texts[start : start + 20])
            body = await self._post_json(
                "/compatible-mode/v1/embeddings",
                {"model": self._model, "input": batch, "encoding_format": "float"},
            )
            # Indices restart at zero in each response. Never return partial batches.
            vectors.extend(self._parse_embeddings_response(body, expected_count=len(batch)))
        return vectors

    def _parse_embeddings_response(self, body: Any, *, expected_count: int) -> list[list[float]]:
        secrets = self._secret_values()
        if not isinstance(body, dict):
            raise RAGProviderResponseError(
                "Embedding response payload must be a JSON object",
                provider=self.provider_name,
                secrets=secrets,
            )

        data = body.get("data")
        if not isinstance(data, list) or len(data) != expected_count:
            actual = len(data) if isinstance(data, list) else type(data).__name__
            raise RAGProviderResponseError(
                f"Embedding response count mismatch: expected {expected_count}, got {actual}",
                provider=self.provider_name,
                secrets=secrets,
            )

        ordered: list[list[float] | None] = [None] * expected_count
        seen_indices: set[int] = set()
        for item in data:
            if not isinstance(item, dict):
                raise RAGProviderResponseError(
                    "Embedding item must be a JSON object",
                    provider=self.provider_name,
                    secrets=secrets,
                )
            idx = item.get("index")
            if not _is_exact_int(idx) or idx < 0 or idx >= expected_count:
                raise RAGProviderResponseError(
                    "Embedding item index out of range",
                    provider=self.provider_name,
                    secrets=secrets,
                )
            if idx in seen_indices:
                raise RAGProviderResponseError(
                    f"Duplicate embedding item index: {idx}",
                    provider=self.provider_name,
                    secrets=secrets,
                )
            seen_indices.add(idx)

            raw_vec = item.get("embedding")
            if not isinstance(raw_vec, list) or len(raw_vec) != self._vector_dim:
                actual_dim = len(raw_vec) if isinstance(raw_vec, list) else type(raw_vec).__name__
                raise RAGProviderResponseError(
                    f"Embedding vector dimension mismatch at index {idx}: "
                    f"expected {self._vector_dim}, got {actual_dim}",
                    provider=self.provider_name,
                    secrets=secrets,
                )

            vector: list[float] = []
            for pos, element in enumerate(raw_vec):
                if not _is_finite_number(element):
                    raise RAGProviderResponseError(
                        f"Non-finite or non-numeric embedding value at index {idx}, pos {pos}",
                        provider=self.provider_name,
                        secrets=secrets,
                    )
                vector.append(float(element))
            ordered[idx] = vector

        if any(vec is None for vec in ordered):
            raise RAGProviderResponseError(
                "Incomplete embedding index mapping in provider response",
                provider=self.provider_name,
                secrets=secrets,
            )
        return [vec for vec in ordered if vec is not None]


class DashScopeRerankProvider(_DashScopeHTTPBase):
    """DashScope rerank adapter (default: qwen3.7-text-rerank)."""

    def __init__(
        self,
        *,
        base_url: str = DASHSCOPE_BASE_URL,
        api_key: SecretStr | str,
        model: str = RERANK_MODEL,
        timeout: float = 15.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if model != RERANK_MODEL:
            raise ValueError("Unexpected DashScope rerank model")
        super().__init__(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            http_client=http_client,
        )
        self._model = model.strip()

    @property
    def model_name(self) -> str:
        return self._model

    def __repr__(self) -> str:
        return f"DashScopeRerankProvider(model={self._model!r}, timeout={self._timeout})"

    async def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        top_n: int | None = None,
    ) -> list[RerankResult]:
        """Rerank documents and return validated scores mapped back to original indices."""
        if not query.strip():
            raise ValueError("query must not be empty")
        if not documents:
            return []
        if top_n is not None and top_n <= 0:
            raise ValueError("top_n must be positive when provided")

        payload: dict[str, Any] = {
            "model": self._model,
            "query": query,
            "documents": list(documents),
            "return_documents": False,
        }
        if top_n is not None:
            payload["top_n"] = top_n

        body = await self._post_json("/compatible-api/v1/reranks", payload)
        return self._parse_rerank_response(
            body,
            doc_count=len(documents),
            top_n=top_n,
        )

    def _parse_rerank_response(
        self,
        body: Any,
        *,
        doc_count: int,
        top_n: int | None,
    ) -> list[RerankResult]:
        secrets = self._secret_values()
        if not isinstance(body, dict):
            raise RAGProviderResponseError(
                "Rerank response payload must be a JSON object",
                provider=self.provider_name,
                secrets=secrets,
            )

        raw_results = body.get("results")
        if not isinstance(raw_results, list):
            raise RAGProviderResponseError(
                "Rerank response must contain a 'results' list",
                provider=self.provider_name,
                secrets=secrets,
            )

        max_allowed = min(doc_count, top_n) if top_n is not None else doc_count
        if len(raw_results) != max_allowed:
            raise RAGProviderResponseError(
                f"Rerank count mismatch: {len(raw_results)} != {max_allowed}",
                provider=self.provider_name,
                secrets=secrets,
            )

        parsed: list[RerankResult] = []
        seen_indices: set[int] = set()
        for item in raw_results:
            if not isinstance(item, dict):
                raise RAGProviderResponseError(
                    "Rerank result item must be a JSON object",
                    provider=self.provider_name,
                    secrets=secrets,
                )
            idx = item.get("index")
            if not _is_exact_int(idx) or idx < 0 or idx >= doc_count:
                raise RAGProviderResponseError(
                    "Rerank result index out of bounds",
                    provider=self.provider_name,
                    secrets=secrets,
                )
            if idx in seen_indices:
                raise RAGProviderResponseError(
                    f"Duplicate rerank result index: {idx}",
                    provider=self.provider_name,
                    secrets=secrets,
                )
            seen_indices.add(idx)

            score = item.get("relevance_score")
            if not _is_finite_number(score):
                raise RAGProviderResponseError(
                    f"Non-finite or invalid rerank score at index {idx}",
                    provider=self.provider_name,
                    secrets=secrets,
                )
            parsed.append(RerankResult(index=idx, score=float(score)))

        parsed.sort(key=lambda item: (-item.score, item.index))
        return parsed


def create_embedding_provider(
    settings: Settings,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> DenseEmbeddingProvider:
    """Instantiate the configured DenseEmbeddingProvider from application settings."""
    provider = settings.embedding_provider.strip().lower()
    if provider == "dashscope":
        return DashScopeDenseEmbeddingProvider(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.embedding_model,
            vector_dim=settings.embedding_vector_dim,
            timeout=settings.dashscope_timeout,
            http_client=http_client,
        )
    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider!r}")


def create_rerank_provider(
    settings: Settings,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> RerankProvider:
    """Instantiate the configured RerankProvider from application settings."""
    provider = settings.rerank_provider.strip().lower()
    if provider == "dashscope":
        return DashScopeRerankProvider(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.rerank_model,
            timeout=settings.dashscope_timeout,
            http_client=http_client,
        )
    raise ValueError(f"Unsupported rerank provider: {settings.rerank_provider!r}")
