"""Unit tests for pre-ingestion knowledge validation, chunking, and manifest generation."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest

from ecommerce_customer_agent.rag.chunker import (
    DEFAULT_CHUNK_MAX_TOKENS,
    DEFAULT_CHUNK_OVERLAP_TOKENS,
    KnowledgeValidationError,
    MarkdownKnowledgeChunker,
    derive_chunk_id,
    derive_point_id,
    parse_and_validate_document,
)
from ecommerce_customer_agent.rag.sparse import SPARSE_ENCODER_VERSION, SparseTokenEncoder

REPO_ROOT = Path(__file__).resolve().parents[2]
KB_ROOT = REPO_ROOT / "data" / "knowledge_base"


def _make_doc(
    body: str,
    *,
    document_id: str = "kb-test-sample",
    version: str = "2026.12.v1",
    status: str = "published",
    effective_from: int = 1796083200,
    effective_to: int | None = None,
    product_model: str = "NOVA-X1-PRO",
    doc_type: str = "manual",
    extra_yaml: str = "",
) -> str:
    eff_to_line = "null" if effective_to is None else str(effective_to)
    extra_block = f"{extra_yaml.strip()}\n" if extra_yaml.strip() else ""
    return (
        "---\n"
        f"document_id: {document_id}\n"
        f"version: {version}\n"
        f"status: {status}\n"
        f"effective_from: {effective_from}\n"
        f"effective_to: {eff_to_line}\n"
        f"product_model: {product_model}\n"
        f"doc_type: {doc_type}\n"
        f"{extra_block}"
        "---\n\n"
        f"{body}\n"
    )


def test_synthetic_knowledge_base_validates_and_builds_repeatable_manifest() -> None:
    """All authored KB files validate cleanly and yield byte-identical manifests across runs."""
    chunker_a = MarkdownKnowledgeChunker()
    chunker_b = MarkdownKnowledgeChunker()

    docs_a, chunks_a, manifest_a = chunker_a.load_directory(KB_ROOT)
    docs_b, chunks_b, manifest_b = chunker_b.load_directory(KB_ROOT)

    assert len(docs_a) >= 8
    assert len(chunks_a) >= len(docs_a)
    assert manifest_a == manifest_b
    assert manifest_a.manifest_digest == manifest_b.manifest_digest
    assert manifest_a.to_canonical_json() == manifest_b.to_canonical_json()
    assert [c.chunk_id for c in chunks_a] == [c.chunk_id for c in chunks_b]
    assert [c.point_id for c in chunks_a] == [c.point_id for c in chunks_b]

    # Verify encoder & dictionary metadata are embedded in manifest.
    assert manifest_a.sparse_encoder_version == SPARSE_ENCODER_VERSION
    assert len(manifest_a.dictionary_digest) == 64
    assert len(manifest_a.stopwords_digest) == 64

    # Verify active & trap sample coverage for PR-04 / PR-05.
    by_doc_ver = {(d.metadata.document_id, d.metadata.version): d.metadata for d in docs_a}
    assert ("kb-prod-nova-x1-pro-manual", "2026.12.v1") in by_doc_ver
    assert ("kb-prod-nova-x1-pro-faq", "2026.12.v1") in by_doc_ver
    assert ("kb-prod-mag-case-x1-manual", "2026.12.v1") in by_doc_ver
    # Wrong-model trap
    assert by_doc_ver[("kb-prod-sonic-buds-2-manual", "2026.12.v1")].product_model == "SONIC-BUDS-2"
    # Draft trap
    assert by_doc_ver[("kb-prod-nova-x1-pro-manual", "2027.01.v2")].status == "draft"
    # Expired policy v1 vs active policy v2
    assert by_doc_ver[("kb-policy-return-exchange", "2026.06.v1")].effective_to == 1796083200
    assert by_doc_ver[("kb-policy-return-exchange", "2026.12.v2")].effective_to is None
    # Future effective_from trap
    assert by_doc_ver[("kb-policy-warranty-extended", "2027.03.v1")].effective_from == 1803859200

    # Every chunk payload carries full SPEC §4.1 metadata and valid UUIDv5 point_id.
    required_payload_keys = {
        "document_id",
        "version",
        "status",
        "effective_from",
        "effective_to",
        "product_model",
        "doc_type",
        "section_title",
    }
    for chunk in chunks_a:
        payload = chunk.to_qdrant_payload()
        assert required_payload_keys.issubset(payload.keys())
        parsed_uuid = uuid.UUID(chunk.point_id)
        assert parsed_uuid.version == 5
        assert chunk.point_id == derive_point_id(chunk.chunk_id)
        assert chunk.token_count <= DEFAULT_CHUNK_MAX_TOKENS


def test_h1_h3_section_paths_and_fenced_code_headings() -> None:
    """H1-H3 hierarchy is preserved while # comments inside fenced code blocks are ignored."""
    body = (
        "# 产品总览\n\n"
        "简介段落。\n\n"
        "## 故障排查\n\n"
        "### 错误码 E04 排查\n\n"
        "步骤一：断开充电线并静置。\n\n"
        "```text\n"
        "# 这不是标题\n"
        "E04=TEMP_GUARD\n"
        "```\n\n"
        "## 日常保养\n\n"
        "保持接口干燥。\n"
    )
    parsed = parse_and_validate_document(_make_doc(body), source_path="synthetic.md")
    chunks = MarkdownKnowledgeChunker().chunk_document(parsed)

    paths = [c.section_path for c in chunks]
    titles = [c.section_title for c in chunks]
    assert paths == [
        "产品总览",
        "产品总览 > 故障排查 > 错误码 E04 排查",
        "产品总览 > 日常保养",
    ]
    assert titles == ["产品总览", "错误码 E04 排查", "日常保养"]
    assert "# 这不是标题" in chunks[1].content


def test_long_section_chunking_respects_max_tokens_and_overlap() -> None:
    """Long sections split within target token bounds and carry overlapping tail context."""
    paragraphs = [
        (
            f"第 {i} 段排查说明：请检查星辰设备接口干燥清洁，"
            "并确认使用原装充电器与合规数据线进行稳定充电测试。"
        )
        for i in range(1, 35)
    ]
    body = "# 详细手册\n\n## 深度排查\n\n" + "\n\n".join(paragraphs)
    parsed = parse_and_validate_document(_make_doc(body), source_path="long.md")

    chunker = MarkdownKnowledgeChunker(
        min_tokens=400,
        max_tokens=DEFAULT_CHUNK_MAX_TOKENS,
        overlap_tokens=DEFAULT_CHUNK_OVERLAP_TOKENS,
    )
    chunks = chunker.chunk_document(parsed)

    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk.token_count <= DEFAULT_CHUNK_MAX_TOKENS
        assert chunk.section_path == "详细手册 > 深度排查"
        assert chunk.section_title == "深度排查"

    # Consecutive chunks share overlapping tail tokens from the preceding chunk.
    tail_probe = chunks[0].content[-24:]
    assert tail_probe in chunks[1].content


def test_chunk_id_and_point_id_stability() -> None:
    """chunk_id and point_id are deterministic and sensitive to version/path/content changes."""
    cid_1 = derive_chunk_id(
        document_id="kb-doc",
        version="2026.12.v1",
        section_path="A > B",
        chunk_index=0,
        content_digest="abc123",
    )
    cid_2 = derive_chunk_id(
        document_id="kb-doc",
        version="2026.12.v1",
        section_path="A > B",
        chunk_index=0,
        content_digest="abc123",
    )
    cid_changed_version = derive_chunk_id(
        document_id="kb-doc",
        version="2026.12.v2",
        section_path="A > B",
        chunk_index=0,
        content_digest="abc123",
    )

    assert cid_1 == cid_2
    assert derive_point_id(cid_1) == derive_point_id(cid_2)
    assert cid_1 != cid_changed_version
    assert derive_point_id(cid_1) != derive_point_id(cid_changed_version)


def test_metadata_validation_rejects_invalid_schemas() -> None:
    """Malformed frontmatter, extra fields, bad enums, or inverted intervals are rejected."""
    with pytest.raises(KnowledgeValidationError) as exc_missing:
        parse_and_validate_document("# No frontmatter\n", source_path="bad.md")
    assert "missing_yaml_frontmatter" in exc_missing.value.violations

    with pytest.raises(KnowledgeValidationError):
        parse_and_validate_document(
            _make_doc("# Title\nBody", extra_yaml="unknown_key: 123"),
            source_path="extra.md",
        )

    with pytest.raises(KnowledgeValidationError):
        parse_and_validate_document(
            _make_doc("# Title\nBody", status="active"),
            source_path="bad_status.md",
        )

    with pytest.raises(KnowledgeValidationError):
        parse_and_validate_document(
            _make_doc("# Title\nBody", effective_from=1796083200, effective_to=1796083200),
            source_path="bad_interval.md",
        )

    with pytest.raises(KnowledgeValidationError):
        parse_and_validate_document(
            _make_doc("# Title\nBody", doc_type="blog"),
            source_path="bad_doc_type.md",
        )


@pytest.mark.parametrize(
    ("label", "forbidden_snippet"),
    [
        ("currency_price", "目前促销售价为 ¥4299.00，欢迎选购。"),
        ("labeled_price", "该机型目录价：4999 元，具体以页面为准。"),
        ("live_stock", "仓库当前库存 35 件，随时可能售罄。"),
        ("stock_units", "门店现货 12 台可直接发走。"),
        ("order_id", "参考订单 ORD-1001 的处理方式。"),
        ("order_status", "订单状态：已发货，正在派送中。"),
    ],
)
def test_content_validator_rejects_realtime_business_data(
    label: str, forbidden_snippet: str
) -> None:
    raw = _make_doc(f"# 标题\n\n{forbidden_snippet}")
    with pytest.raises(KnowledgeValidationError) as exc_info:
        parse_and_validate_document(raw, source_path=f"{label}.md")
    assert any(v.startswith("realtime_business_data:") for v in exc_info.value.violations)


@pytest.mark.parametrize(
    ("label", "pii_snippet", "secret_token"),
    [
        ("phone", "如有疑问请致电 13812345678 联系专员。", "13812345678"),
        ("id_card", "核验身份证号 110101199003071234 后办理。", "110101199003071234"),
        ("address", "退货请寄往北京市朝阳区建国路88号院3号楼1201室。", "建国路88号"),
        ("api_key", "内部测试使用 sk-secretToken1234567890 访问。", "sk-secretToken1234567890"),
        ("email", "请联系测试邮箱 agent.ops@example.com 核实。", "agent.ops@example.com"),
    ],
)
def test_content_validator_rejects_pii_without_leaking_raw_value(
    label: str, pii_snippet: str, secret_token: str
) -> None:
    raw = _make_doc(f"# 标题\n\n{pii_snippet}")
    with pytest.raises(KnowledgeValidationError) as exc_info:
        parse_and_validate_document(raw, source_path=f"{label}.md")
    assert any(v.startswith("pii_") for v in exc_info.value.violations)
    # Exception text must never echo raw PII/secret values.
    assert secret_token not in str(exc_info.value)


def test_dictionary_change_updates_manifest_digest(tmp_path: Path) -> None:
    """Changing the fixed dictionary changes dictionary_digest and manifest_digest."""
    custom_dict = tmp_path / "dict_v2.txt"
    custom_dict.write_text("超级快充 5000 n\n自定义新词 5000 n\n", encoding="utf-8")

    default_encoder = SparseTokenEncoder()
    custom_encoder = SparseTokenEncoder(dict_path=custom_dict)

    default_chunker = MarkdownKnowledgeChunker(sparse_encoder=default_encoder)
    custom_chunker = MarkdownKnowledgeChunker(sparse_encoder=custom_encoder)
    _, _, manifest_default = default_chunker.load_directory(KB_ROOT)
    _, _, manifest_custom = custom_chunker.load_directory(KB_ROOT)

    assert manifest_default.dictionary_digest != manifest_custom.dictionary_digest
    assert manifest_default.manifest_digest != manifest_custom.manifest_digest


def test_duplicate_document_version_in_directory_is_rejected(tmp_path: Path) -> None:
    products = tmp_path / "products"
    products.mkdir()
    doc = _make_doc("# 手册\n\n正文内容。")
    (products / "a.md").write_text(doc, encoding="utf-8")
    (products / "b.md").write_text(doc, encoding="utf-8")

    with pytest.raises(KnowledgeValidationError) as exc_info:
        MarkdownKnowledgeChunker().load_directory(tmp_path)
    assert any(v.startswith("duplicate_document_version:") for v in exc_info.value.violations)
