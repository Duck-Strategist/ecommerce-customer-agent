"""Verify the Qwen wire contracts without DNS, real credentials or provider calls."""

import json
from typing import Any

import httpx
import httpx2
import pytest
from openai import DefaultAsyncHttpxClient
from pydantic import SecretStr, ValidationError

from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.graph.llm import OpenAICompatibleLLMClient
from ecommerce_customer_agent.rag.collection import VectorSpaceBinding
from ecommerce_customer_agent.rag.providers import (
    DashScopeDenseEmbeddingProvider,
    DashScopeRerankProvider,
    RAGProviderHTTPError,
    RAGProviderResponseError,
    create_embedding_provider,
    create_rerank_provider,
)

FAKE_KEY = "synthetic-test-credential"
BASE = "https://demo.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"


def settings(**kwargs: Any) -> Settings:
    return Settings(_env_file=None, llm_api_key=SecretStr(FAKE_KEY), **kwargs)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "url",
    [
        "https://api.siliconflow.cn/v1",
        "http://dashscope.aliyuncs.com/compatible-mode/v1",
        "https://dashscope.aliyuncs.com.invalid/compatible-mode/v1",
        "https://dashscope.aliyuncs.com@invalid/compatible-mode/v1",
        BASE + "?next=https://invalid",
    ],
)
def test_single_credential_cannot_be_sent_to_old_or_invalid_endpoint(url: str) -> None:
    with pytest.raises(ValidationError):
        settings(llm_base_url=url)
    with pytest.raises(ValueError):
        DashScopeRerankProvider(base_url=url, api_key=FAKE_KEY)


def test_single_model_and_new_collection_binding() -> None:
    s = settings()
    assert s.llm_fast_model == s.llm_main_model == "qwen3.7-flash"
    with pytest.raises(ValidationError):
        settings(llm_main_model="other")
    legacy = VectorSpaceBinding("siliconflow", "BAAI/bge-m3", 1024, s.sparse_encoder_version)
    current = VectorSpaceBinding.from_settings(s)
    assert current.build_collection_name() != legacy.build_collection_name()
    with pytest.raises(ValueError):
        create_embedding_provider(settings(embedding_provider="siliconflow"))
    with pytest.raises(ValueError):
        create_rerank_provider(settings(rerank_model="other"))
    with pytest.raises(ValueError):
        DashScopeDenseEmbeddingProvider(api_key=FAKE_KEY, vector_dim=512)


async def test_embedding_reorders_each_batch_and_preserves_input_order() -> None:
    sizes = []

    def respond(req: httpx.Request) -> httpx.Response:
        assert str(req.url) == BASE + "/embeddings"
        assert req.headers["authorization"] == f"Bearer {FAKE_KEY}"
        payload = json.loads(req.content)
        assert payload["model"] == "qwen3.7-text-embedding-flash"
        batch = payload["input"]
        sizes.append(len(batch))
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [int(batch[i])] * 1024}
                    for i in reversed(range(len(batch)))
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = create_embedding_provider(settings(llm_base_url=BASE + "/"), http_client=client)
        vectors = await provider.embed_texts([str(i) for i in range(41)])
        assert [v[0] for v in vectors] == list(range(41))
        assert sizes == [20, 20, 1]


async def test_failed_second_batch_rejects_whole_request() -> None:
    def respond(req: httpx.Request) -> httpx.Response:
        count = len(json.loads(req.content)["input"])
        if count < 20:
            return httpx.Response(429, text=FAKE_KEY)
        return httpx.Response(
            200, json={"data": [{"index": i, "embedding": [1] * 1024} for i in range(count)]}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = create_embedding_provider(settings(), http_client=client)
        with pytest.raises(RAGProviderHTTPError) as exc:
            await provider.embed_texts(["synthetic"] * 21)
        assert exc.value.retryable and FAKE_KEY not in str(exc.value)


async def test_flat_rerank_contract_rejects_missing_scores() -> None:
    def respond(req: httpx.Request) -> httpx.Response:
        assert str(req.url) == BASE.replace("compatible-mode", "compatible-api") + "/reranks"
        assert req.headers["authorization"] == f"Bearer {FAKE_KEY}"
        assert json.loads(req.content) == {
            "query": "Q",
            "documents": ["A", "B"],
            "return_documents": False,
            "top_n": 2,
            "model": "qwen3.7-text-rerank",
        }
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 1}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        provider = create_rerank_provider(settings(llm_base_url=BASE), http_client=client)
        with pytest.raises(RAGProviderResponseError):
            await provider.rerank("Q", ["A", "B"], top_n=2)


async def test_qwen_both_roles_send_non_thinking_json_and_redact_errors() -> None:
    seen = []

    def respond(req: httpx2.Request) -> httpx2.Response:
        assert str(req.url) == BASE + "/chat/completions"
        assert req.headers["authorization"] == f"Bearer {FAKE_KEY}"
        payload = json.loads(req.content)
        assert payload["model"] == "qwen3.7-flash" and payload["enable_thinking"] is False
        assert payload["response_format"] == {"type": "json_object"}
        assert "13812345678" not in str(payload)
        seen.append(payload["model"])
        if len(seen) > 2:
            return httpx2.Response(400, json={"error": {"message": FAKE_KEY}})
        answer = '{"intent":"presales"}' if len(seen) == 1 else '{"clarify_message":"model?"}'
        return httpx2.Response(
            200,
            json={
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": answer},
                    }
                ]
            },
        )

    http = DefaultAsyncHttpxClient(transport=httpx2.MockTransport(respond), follow_redirects=False)
    llm = OpenAICompatibleLLMClient(settings(llm_base_url=BASE), http_client=http)
    try:
        assert (await llm.route_intent(masked_input="13812345678")).intent == "presales"
        assert (await llm.plan_presales_query(masked_input="13812345678")).tool_name is None
        with pytest.raises(RuntimeError) as exc:
            await llm.route_intent(masked_input="test")
        assert FAKE_KEY not in str(exc.value)
        assert len(seen) == 3
    finally:
        await llm.aclose()
