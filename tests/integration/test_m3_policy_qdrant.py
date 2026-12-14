"""M3 policy evidence on isolated native hybrid storage, without cloud calls."""

from evals.runners.m3_preflight import KB, SUBDIRS, dev_files, parse_files

from ecommerce_customer_agent.rag.chunker import MarkdownKnowledgeChunker
from ecommerce_customer_agent.rag.collection import QdrantCollectionManager
from ecommerce_customer_agent.rag.indexer import KnowledgeIndexer
from ecommerce_customer_agent.rag.publisher import KnowledgePublisher
from ecommerce_customer_agent.rag.retriever import HybridKnowledgeRetriever
from tests.integration.test_hybrid_search_qdrant import (
    _LexicalOverlapMockReranker,
    _TokenProjectionEmbeddingProvider,
)


async def test_m3_policy_versions_and_citations(
    isolated_qdrant_collection: QdrantCollectionManager,
) -> None:
    manager = isolated_qdrant_collection
    docs, chunks, kb = MarkdownKnowledgeChunker().load_directory(KB, subdirs=SUBDIRS)
    dense = _TokenProjectionEmbeddingProvider()
    indexer = KnowledgeIndexer(collection_manager=manager, embedding_provider=dense)
    publisher = KnowledgePublisher(
        collection_manager=manager, now_fn=lambda: 1700000000, min_verification_lead_seconds=0
    )
    for doc in sorted(docs, key=lambda d: d.metadata.effective_from):
        meta = doc.metadata
        if meta.doc_type != "policy":
            continue
        await indexer.ingest_manifest_document(doc, kb)
        if meta.status == "published":
            result = await publisher.schedule_publish(
                document_id=meta.document_id,
                new_version=meta.version,
                switch_at=meta.effective_from,
                new_effective_to=meta.effective_to,
                min_lead_seconds=0,
                expected_chunks=[
                    c
                    for c in kb.chunks
                    if c.document_id == meta.document_id and c.version == meta.version
                ],
            )
            assert result.outcome == "published"
    search = HybridKnowledgeRetriever(
        collection_manager=manager,
        embedding_provider=dense,
        rerank_provider=_LexicalOverlapMockReranker(),
    )
    cases, evidence = parse_files(dev_files())
    prompts = {c.case_id: c.turns[0].input for c in cases}
    source = {c.chunk_id: c for c in chunks}
    for e in evidence:
        response = await search.retrieve(prompts[e.case_id], as_of=e.as_of, policy_only=True)
        assert not set(e.forbidden_chunk_ids).intersection(
            c.chunk_id for c in response.calibration_candidates
        )
        for hit in response.evidence:
            c = source[hit.chunk_id]
            assert (
                hit.doc_type == "policy" and c.content == hit.content and c.version == hit.version
            )
            assert c.effective_from <= e.as_of and (
                c.effective_to is None or e.as_of < c.effective_to
            )
        # Probe each annotation with its exact source text, independent of paraphrase quality.
        for cid in e.expected_chunk_ids:
            probe = await search.retrieve(source[cid].content, as_of=e.as_of, policy_only=True)
            assert cid in {hit.chunk_id for hit in probe.evidence}
    service = next(c for c in chunks if c.document_id == "kb-policy-after-sales-service")
    for offset in (-1, 0, 1):
        probe = await search.retrieve(
            service.content, as_of=service.effective_from + offset, policy_only=True
        )
        assert (service.chunk_id in {h.chunk_id for h in probe.evidence}) == (offset >= 0)
