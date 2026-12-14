"""Unit tests for DashScope dense embedding and rerank provider adapters."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from ecommerce_customer_agent.rag.providers import (
    DashScopeDenseEmbeddingProvider,
    DashScopeRerankProvider,
    RAGProviderError,
    RAGProviderHTTPError,
    RAGProviderResponseError,
    RAGProviderTimeoutError,
    RerankResult,
)

_SENSITIVE_API_KEY = "sk-dashscope-unit-test-secret-998877"
_SENSITIVE_CUSTOM_KEY = "CUSTOM_SF_KEY_ALPHA_776655"
_SENSITIVE_PHONE = "13812345678"
_SENSITIVE_ADDRESS = "北京市朝阳区建国路88号院3号楼1201室"


def _make_mock_client(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        transport=httpx.MockTransport(handler),
    )


async def test_embedding_provider_maps_out_of_order_indices_and_validates_dim() -> None:
    vec0 = [0.25] * 1024
    vec1 = [0.75] * 1024
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": vec1},
                    {"index": 0, "embedding": vec0},
                ]
            },
        )

    async with _make_mock_client(handler) as client:
        provider = DashScopeDenseEmbeddingProvider(
            api_key=SecretStr(_SENSITIVE_API_KEY),
            http_client=client,
        )
        vectors = await provider.embed_texts(["first", "second"])

    assert captured["url"] == "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings"
    assert captured["auth"] == f"Bearer {_SENSITIVE_API_KEY}"
    assert captured["body"]["model"] == "qwen3.7-text-embedding-flash"
    assert vectors == [vec0, vec1]
    assert _SENSITIVE_API_KEY not in repr(provider)


async def test_embedding_provider_empty_input_skips_http_call() -> None:
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"data": []})

    async with _make_mock_client(handler) as client:
        provider = DashScopeDenseEmbeddingProvider(api_key="k", http_client=client)
        assert await provider.embed_texts([]) == []

    assert called is False


@pytest.mark.parametrize(
    "payload",
    [
        {"data": [{"index": 0, "embedding": [0.1] * 512}]},  # wrong dim
        {"data": []},  # count mismatch
        {"data": [{"index": 1, "embedding": [0.1] * 1024}]},  # index out of bounds
        {
            "data": [
                {"index": 0, "embedding": [0.1] * 1024},
                {"index": 0, "embedding": [0.2] * 1024},
            ]
        },  # duplicate index for 2 inputs
        {"data": [{"index": True, "embedding": [0.1] * 1024}]},  # bool index
    ],
)
async def test_embedding_provider_rejects_invalid_schema_or_dim(payload: dict[str, Any]) -> None:
    inputs = ["a", "b"] if len(payload["data"]) == 2 else ["a"]

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    async with _make_mock_client(handler) as client:
        provider = DashScopeDenseEmbeddingProvider(api_key="k", http_client=client)
        with pytest.raises(RAGProviderResponseError):
            await provider.embed_texts(inputs)


@pytest.mark.parametrize("raw_token", ["NaN", "Infinity", "-Infinity"])
async def test_embedding_provider_rejects_non_finite_values(raw_token: str) -> None:
    raw_vec = ",".join(["0.1"] * 1023 + [raw_token])
    raw_body = f'{{"data": [{{"index": 0, "embedding": [{raw_vec}]}}]}}'

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=raw_body.encode("utf-8"),
            headers={"content-type": "application/json"},
        )

    async with _make_mock_client(handler) as client:
        provider = DashScopeDenseEmbeddingProvider(api_key="k", http_client=client)
        with pytest.raises(RAGProviderResponseError, match="Non-finite"):
            await provider.embed_texts(["hello"])


async def test_embedding_provider_masks_sensitive_markers_on_http_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            text=(
                f"Unauthorized Authorization: Bearer {_SENSITIVE_API_KEY} "
                f"key={_SENSITIVE_CUSTOM_KEY} phone={_SENSITIVE_PHONE} addr={_SENSITIVE_ADDRESS}"
            ),
        )

    async with _make_mock_client(handler) as client:
        provider = DashScopeDenseEmbeddingProvider(
            api_key=SecretStr(_SENSITIVE_CUSTOM_KEY),
            http_client=client,
        )
        with pytest.raises(RAGProviderHTTPError) as exc_info:
            await provider.embed_texts(["hello"])

    exc = exc_info.value
    assert exc.status_code == 401
    assert exc.retryable is False
    for secret in (_SENSITIVE_API_KEY, _SENSITIVE_CUSTOM_KEY, _SENSITIVE_PHONE, "建国路88号"):
        assert secret not in str(exc)
        assert secret not in exc.safe_detail


async def test_embedding_provider_masks_sensitive_markers_on_timeout() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout(
            f"Timeout while sending Bearer {_SENSITIVE_API_KEY} for {_SENSITIVE_PHONE}"
        )

    async with _make_mock_client(handler) as client:
        provider = DashScopeDenseEmbeddingProvider(
            api_key=SecretStr(_SENSITIVE_API_KEY),
            http_client=client,
        )
        with pytest.raises(RAGProviderTimeoutError) as exc_info:
            await provider.embed_texts(["hello"])

    exc = exc_info.value
    assert exc.retryable is True
    assert _SENSITIVE_API_KEY not in str(exc)
    assert _SENSITIVE_PHONE not in str(exc)


async def test_rerank_provider_sorts_and_maps_original_indices() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "qwen3.7-text-rerank"
        assert body["top_n"] == 2
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 2, "relevance_score": 0.42},
                    {"index": 0, "relevance_score": 0.91},
                ]
            },
        )

    async with _make_mock_client(handler) as client:
        provider = DashScopeRerankProvider(
            api_key=SecretStr(_SENSITIVE_API_KEY),
            http_client=client,
        )
        results = await provider.rerank("蓝牙断连", ["doc0", "doc1", "doc2"], top_n=2)

    assert results == [
        RerankResult(index=0, score=0.91),
        RerankResult(index=2, score=0.42),
    ]
    assert _SENSITIVE_API_KEY not in repr(provider)


async def test_rerank_provider_empty_documents_skips_http_call() -> None:
    called = False

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"results": []})

    async with _make_mock_client(handler) as client:
        provider = DashScopeRerankProvider(api_key="k", http_client=client)
        assert await provider.rerank("query", []) == []

    assert called is False


@pytest.mark.parametrize(
    "payload",
    [
        {"results": [{"index": 0, "relevance_score": 0.8}, {"index": 0, "relevance_score": 0.7}]},
        {"results": [{"index": -1, "relevance_score": 0.8}]},
        {"results": [{"index": 3, "relevance_score": 0.8}]},
        {"results": [{"index": True, "relevance_score": 0.8}]},
        {"results": [{"index": 0, "relevance_score": "0.8"}]},
        {
            "results": [
                {"index": 0, "relevance_score": 0.9},
                {"index": 1, "relevance_score": 0.8},
                {"index": 2, "relevance_score": 0.7},
            ]
        },  # exceeds top_n=2
    ],
)
async def test_rerank_provider_rejects_invalid_or_duplicate_indices(
    payload: dict[str, Any],
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    async with _make_mock_client(handler) as client:
        provider = DashScopeRerankProvider(api_key="k", http_client=client)
        with pytest.raises(RAGProviderResponseError):
            await provider.rerank("query", ["d0", "d1", "d2"], top_n=2)


@pytest.mark.parametrize("raw_score", ["NaN", "Infinity", "-Infinity"])
async def test_rerank_provider_rejects_non_finite_scores(raw_score: str) -> None:
    raw_body = f'{{"results": [{{"index": 0, "relevance_score": {raw_score}}}]}}'

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=raw_body.encode("utf-8"),
            headers={"content-type": "application/json"},
        )

    async with _make_mock_client(handler) as client:
        provider = DashScopeRerankProvider(api_key="k", http_client=client)
        with pytest.raises(RAGProviderResponseError, match="Non-finite"):
            await provider.rerank("query", ["d0"])


async def test_rerank_provider_masks_sensitive_markers_on_network_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(
            f"Connection failed api_key={_SENSITIVE_CUSTOM_KEY} Bearer {_SENSITIVE_API_KEY}"
        )

    async with _make_mock_client(handler) as client:
        provider = DashScopeRerankProvider(
            api_key=SecretStr(_SENSITIVE_CUSTOM_KEY),
            http_client=client,
        )
        with pytest.raises(RAGProviderError) as exc_info:
            await provider.rerank("query", ["d0"])

    exc = exc_info.value
    assert exc.code == "provider_network_error"
    assert exc.retryable is True
    assert _SENSITIVE_CUSTOM_KEY not in str(exc)
    assert _SENSITIVE_API_KEY not in str(exc)


async def test_owned_client_preserves_v1_path_for_embeddings_and_rerank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_urls.append(str(request.url))
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5] * 1024}]})
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.9}]})

    orig_async_client = httpx.AsyncClient

    def _patched_async_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(handler)
        return orig_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", _patched_async_client)

    embed_provider = DashScopeDenseEmbeddingProvider(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key=SecretStr(_SENSITIVE_API_KEY),
    )
    rerank_provider = DashScopeRerankProvider(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1/",
        api_key=SecretStr(_SENSITIVE_API_KEY),
    )
    try:
        vectors = await embed_provider.embed_texts(["nova x1"])
        reranked = await rerank_provider.rerank("nova x1", ["doc0"])
    finally:
        await embed_provider.aclose()
        await rerank_provider.aclose()

    assert len(vectors) == 1
    assert reranked == [RerankResult(index=0, score=0.9)]
    assert captured_urls == [
        "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings",
        "https://dashscope.aliyuncs.com/compatible-api/v1/reranks",
    ]
