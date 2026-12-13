"""Pre-ingestion knowledge validator, H1-H3 semantic chunker, and deterministic manifest.

Implements SPEC §4.1 & §4.2:
- Enforces full §4.1 metadata schema on every Markdown document.
- Rejects real-time business data (live prices, stock, order statuses/IDs) and
  sensitive PII/secrets before ingestion.
- Splits Markdown by H1-H3 preserving ``section_path`` and ``section_title``,
  targeting 400-600 tokens per chunk with 60-token overlap.
- Derives stable ``chunk_id`` and deterministic Qdrant-compatible UUIDv5
  ``point_id`` and produces a reproducible ``KnowledgeManifest``.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ecommerce_customer_agent.observability.masking import mask_text
from ecommerce_customer_agent.rag.sparse import (
    SPARSE_ENCODER_VERSION,
    SparseTokenEncoder,
    get_default_sparse_encoder,
)

# Fixed UUID namespace for deterministic Qdrant Point IDs (UUIDv5).
QDRANT_POINT_NAMESPACE = uuid.UUID("6b622d70-6f69-4e74-9a01-716472616e74")

DEFAULT_CHUNK_MIN_TOKENS = 400
DEFAULT_CHUNK_MAX_TOKENS = 600
DEFAULT_CHUNK_OVERLAP_TOKENS = 60
MANIFEST_SCHEMA_VERSION = "1.0"

_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_HEADING_RE = re.compile(r"^(#{1,3})[ \t]+(.+?)[ \t]*#*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_TOKEN_UNIT_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]|[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*|[^\s\w]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?])\s+|\n+")

# Real-time business data rejection patterns (SPEC §4.1).
_LIVE_PRICE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "live_currency_amount",
        re.compile(r"[¥￥$]\s*\d+(?:,\d{3})*(?:\.\d{1,2})?"),
    ),
    (
        "live_price_label",
        re.compile(
            r"(?:现价|售价|目录价|促销价|到手价|实时价格|单价|实付)\s*[:：]?\s*"
            r"(?:人民币|RMB|¥|￥)?\s*\d+(?:,\d{3})*(?:\.\d{1,2})?\s*元?"
        ),
    ),
    (
        "live_rmb_amount",
        re.compile(r"(?i)\bRMB\s*\d+(?:,\d{3})*(?:\.\d{1,2})?\b"),
    ),
)

_LIVE_STOCK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "live_stock_label",
        re.compile(
            r"(?i)(?:当前库存|实时库存|剩余库存|库存数量|库存余量|现货数量|stock_qty)\s*[:：]?\s*\d+"
        ),
    ),
    (
        "live_stock_units",
        re.compile(r"(?:现货|仅剩|库存)\s*\d+\s*(?:件|台|个|套|盒)"),
    ),
)

_LIVE_ORDER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "live_order_id",
        re.compile(r"\bORD-\d{3,}\b"),
    ),
    (
        "live_order_item_id",
        re.compile(r"\bITEM-\d{3,}-\d+\b"),
    ),
    (
        "live_order_status",
        re.compile(r"(?:订单状态|当前物流状态|运单号)\s*[:：]\s*\S+"),
    ),
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


class KnowledgeValidationError(ValueError):
    """Raised when a knowledge document fails §4.1 metadata or content validation."""

    def __init__(self, source: str, violations: list[str]) -> None:
        self.source = source
        self.violations = tuple(violations)
        summary = "; ".join(violations)
        super().__init__(f"Knowledge validation failed for {source}: {summary}")


class DocumentMetadata(BaseModel):
    """SPEC §4.1 required metadata schema for every knowledge document."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]{1,127}$")
    version: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    status: Literal["draft", "published", "archived"]
    effective_from: int
    effective_to: int | None = None
    product_model: str = Field(pattern=r"^[A-Z0-9][A-Z0-9-]{0,63}$")
    doc_type: Literal["manual", "policy", "faq"]

    @field_validator("effective_from", "effective_to", mode="before")
    @classmethod
    def _reject_bool_timestamps(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Timestamp must be an integer UTC epoch second, not boolean")
        return value

    @field_validator("effective_from")
    @classmethod
    def _validate_non_negative_start(cls, value: int) -> int:
        if value < 0:
            raise ValueError("effective_from must be >= 0")
        return value

    @model_validator(mode="after")
    def _validate_interval(self) -> DocumentMetadata:
        if self.effective_to is not None and self.effective_to <= self.effective_from:
            raise ValueError("effective_to must be strictly greater than effective_from")
        return self


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """Validated knowledge document parsed from Markdown + YAML frontmatter."""

    source_path: str
    metadata: DocumentMetadata
    body: str
    body_digest: str


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """A single versioned semantic chunk ready for indexing and manifest export."""

    chunk_id: str
    point_id: str
    document_id: str
    version: str
    status: Literal["draft", "published", "archived"]
    effective_from: int
    effective_to: int | None
    product_model: str
    doc_type: Literal["manual", "policy", "faq"]
    section_title: str
    section_path: str
    chunk_index: int
    content: str
    content_digest: str
    token_count: int
    sparse_encoder_version: str

    def to_qdrant_payload(self) -> dict[str, Any]:
        """Return Qdrant Point Payload carrying all SPEC §4.1 metadata fields."""
        return {
            "document_id": self.document_id,
            "version": self.version,
            "status": self.status,
            "effective_from": self.effective_from,
            "effective_to": self.effective_to,
            "product_model": self.product_model,
            "doc_type": self.doc_type,
            "section_title": self.section_title,
            "section_path": self.section_path,
            "chunk_id": self.chunk_id,
            "chunk_index": self.chunk_index,
            "content": self.content,
            "content_digest": self.content_digest,
            "token_count": self.token_count,
            "sparse_encoder_version": self.sparse_encoder_version,
        }


class ManifestDocumentEntry(BaseModel):
    """Document-level summary entry in the deterministic knowledge manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_path: str
    document_id: str
    version: str
    status: Literal["draft", "published", "archived"]
    effective_from: int
    effective_to: int | None
    product_model: str
    doc_type: Literal["manual", "policy", "faq"]
    body_digest: str
    chunk_count: int


class ManifestChunkEntry(BaseModel):
    """Chunk-level verification entry in the deterministic knowledge manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str
    point_id: str
    document_id: str
    version: str
    status: Literal["draft", "published", "archived"]
    effective_from: int
    effective_to: int | None
    product_model: str
    doc_type: Literal["manual", "policy", "faq"]
    section_title: str
    section_path: str
    chunk_index: int
    content_digest: str
    token_count: int


class KnowledgeManifest(BaseModel):
    """Deterministic manifest for publish readback verification and eval citations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_version: str = MANIFEST_SCHEMA_VERSION
    sparse_encoder_version: str
    dictionary_digest: str
    stopwords_digest: str
    chunk_min_tokens: int
    chunk_max_tokens: int
    chunk_overlap_tokens: int
    documents: list[ManifestDocumentEntry]
    chunks: list[ManifestChunkEntry]
    manifest_digest: str

    def to_canonical_json(self) -> str:
        """Serialize to deterministic canonical JSON (stable key ordering, UTF-8)."""
        return json.dumps(
            self.model_dump(mode="json"),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )


def estimate_token_count(text: str) -> int:
    """Deterministic local token estimator aligned with Chinese + 3C alphanumeric text."""
    if not text:
        return 0
    return len(_TOKEN_UNIT_RE.findall(text))


def derive_chunk_id(
    *,
    document_id: str,
    version: str,
    section_path: str,
    chunk_index: int,
    content_digest: str,
) -> str:
    """Derive stable chunk_id from (document_id, version, section_path, chunk_index, digest)."""
    raw_key = f"{document_id}\0{version}\0{section_path}\0{chunk_index}\0{content_digest}"
    short_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:12]
    return f"{document_id}@{version}#{chunk_index:03d}-{short_hash}"


def derive_point_id(chunk_id: str) -> str:
    """Deterministically map a stable chunk_id to a Qdrant-compatible UUIDv5 Point ID."""
    return str(uuid.uuid5(QDRANT_POINT_NAMESPACE, chunk_id))


def _validate_content_safety(text: str, violations: list[str]) -> None:
    """Check for sensitive PII/secrets and forbidden real-time business data."""
    if mask_text(text) != text:
        violations.append("pii_or_secret_detected")
    if _EMAIL_RE.search(text):
        violations.append("pii_email_detected")

    for code, pattern in _LIVE_PRICE_PATTERNS:
        if pattern.search(text):
            violations.append(f"realtime_business_data:{code}")
    for code, pattern in _LIVE_STOCK_PATTERNS:
        if pattern.search(text):
            violations.append(f"realtime_business_data:{code}")
    for code, pattern in _LIVE_ORDER_PATTERNS:
        if pattern.search(text):
            violations.append(f"realtime_business_data:{code}")


def parse_and_validate_document(raw_text: str, *, source_path: str) -> ParsedDocument:
    """Parse YAML frontmatter and enforce SPEC §4.1 metadata & content rules."""
    violations: list[str] = []
    match = _FRONTMATTER_RE.match(raw_text)
    if match is None:
        raise KnowledgeValidationError(source_path, ["missing_yaml_frontmatter"])

    raw_frontmatter = match.group(1)
    body = raw_text[match.end() :].strip()

    try:
        loaded = yaml.safe_load(raw_frontmatter)
    except yaml.YAMLError as exc:
        raise KnowledgeValidationError(
            source_path, [f"invalid_yaml_frontmatter:{type(exc).__name__}"]
        ) from exc

    if not isinstance(loaded, dict):
        raise KnowledgeValidationError(source_path, ["frontmatter_must_be_mapping"])

    try:
        metadata = DocumentMetadata.model_validate(loaded)
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(part) for part in err["loc"])
            violations.append(f"metadata:{loc}:{err['type']}")
        raise KnowledgeValidationError(source_path, violations) from exc

    if not body:
        violations.append("empty_document_body")

    # Validate both frontmatter text and body against PII/secrets and live business data.
    _validate_content_safety(raw_frontmatter, violations)
    _validate_content_safety(body, violations)

    if violations:
        # Deduplicate while preserving deterministic order.
        deduped = list(dict.fromkeys(violations))
        raise KnowledgeValidationError(source_path, deduped)

    body_digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return ParsedDocument(
        source_path=source_path,
        metadata=metadata,
        body=body,
        body_digest=body_digest,
    )


@dataclass(frozen=True, slots=True)
class _MarkdownSection:
    section_title: str
    section_path: str
    content: str


def _split_markdown_sections(body: str, fallback_title: str) -> list[_MarkdownSection]:
    """Split Markdown body by H1-H3 headings while preserving full section paths."""
    sections: list[_MarkdownSection] = []
    headings: list[str | None] = [None, None, None]
    buffer: list[str] = []
    in_fence = False

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if not text:
            return
        active_parts = [h for h in headings if h]
        if active_parts:
            section_path = " > ".join(active_parts)
            section_title = active_parts[-1]
        else:
            section_path = fallback_title
            section_title = fallback_title
        sections.append(
            _MarkdownSection(
                section_title=section_title,
                section_path=section_path,
                content=text,
            )
        )

    for line in body.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            buffer.append(line)
            continue

        if not in_fence:
            heading_match = _HEADING_RE.match(line)
            if heading_match is not None:
                flush()
                buffer.clear()
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                headings[level - 1] = title
                for lower in range(level, 3):
                    headings[lower] = None
                continue

        buffer.append(line)

    flush()
    return sections


def _split_oversized_unit(unit: str, max_tokens: int) -> list[str]:
    """Deterministically break a single oversized block into <= max_tokens slices."""
    if estimate_token_count(unit) <= max_tokens:
        return [unit]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(unit) if s.strip()]
    if len(sentences) > 1:
        pieces: list[str] = []
        current: list[str] = []
        current_tokens = 0
        for sentence in sentences:
            s_tokens = estimate_token_count(sentence)
            if s_tokens > max_tokens:
                if current:
                    pieces.append(" ".join(current).strip())
                    current = []
                    current_tokens = 0
                pieces.extend(_split_by_token_spans(sentence, max_tokens))
                continue
            if current and current_tokens + s_tokens > max_tokens:
                pieces.append(" ".join(current).strip())
                current = [sentence]
                current_tokens = s_tokens
            else:
                current.append(sentence)
                current_tokens += s_tokens
        if current:
            pieces.append(" ".join(current).strip())
        return pieces

    return _split_by_token_spans(unit, max_tokens)


def _split_by_token_spans(text: str, max_tokens: int) -> list[str]:
    matches = list(_TOKEN_UNIT_RE.finditer(text))
    if not matches:
        return [text.strip()] if text.strip() else []
    slices: list[str] = []
    idx = 0
    while idx < len(matches):
        end_idx = min(idx + max_tokens, len(matches))
        start_char = matches[idx].start()
        end_char = matches[end_idx - 1].end()
        piece = text[start_char:end_char].strip()
        if piece:
            slices.append(piece)
        idx = end_idx
    return slices


def _extract_tail_overlap(text: str, overlap_tokens: int) -> str:
    """Return the trailing slice of ``text`` containing at most ``overlap_tokens`` tokens."""
    if overlap_tokens <= 0 or not text:
        return ""
    matches = list(_TOKEN_UNIT_RE.finditer(text))
    if not matches:
        return ""
    if len(matches) <= overlap_tokens:
        return text.strip()
    start_char = matches[-overlap_tokens].start()
    return text[start_char:].strip()


def _chunk_section_text(
    text: str,
    *,
    max_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    """Split a single section's body into chunks <= max_tokens with overlap."""
    raw_paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    units: list[str] = []
    for para in raw_paragraphs:
        units.extend(_split_oversized_unit(para, max_tokens))

    if not units:
        return []

    chunks: list[str] = []
    current_units: list[str] = []
    current_tokens = 0

    for unit in units:
        unit_tokens = estimate_token_count(unit)
        if current_units and current_tokens + unit_tokens > max_tokens:
            emitted = "\n\n".join(current_units).strip()
            chunks.append(emitted)

            overlap_text = _extract_tail_overlap(emitted, overlap_tokens)
            overlap_count = estimate_token_count(overlap_text)
            if overlap_text and overlap_count + unit_tokens <= max_tokens:
                current_units = [overlap_text, unit]
                current_tokens = overlap_count + unit_tokens
            else:
                current_units = [unit]
                current_tokens = unit_tokens
        else:
            current_units.append(unit)
            current_tokens += unit_tokens

    if current_units:
        chunks.append("\n\n".join(current_units).strip())

    return chunks


class MarkdownKnowledgeChunker:
    """Deterministic H1-H3 Markdown chunker and manifest builder."""

    def __init__(
        self,
        *,
        min_tokens: int = DEFAULT_CHUNK_MIN_TOKENS,
        max_tokens: int = DEFAULT_CHUNK_MAX_TOKENS,
        overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
        sparse_encoder: SparseTokenEncoder | None = None,
    ) -> None:
        if min_tokens <= 0 or max_tokens < min_tokens:
            raise ValueError("Require 0 < min_tokens <= max_tokens")
        if overlap_tokens < 0 or overlap_tokens >= max_tokens:
            raise ValueError("Require 0 <= overlap_tokens < max_tokens")

        self._min_tokens = min_tokens
        self._max_tokens = max_tokens
        self._overlap_tokens = overlap_tokens
        self._encoder = sparse_encoder or get_default_sparse_encoder()

    @property
    def min_tokens(self) -> int:
        return self._min_tokens

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @property
    def overlap_tokens(self) -> int:
        return self._overlap_tokens

    @property
    def sparse_encoder_version(self) -> str:
        return self._encoder.version

    def chunk_document(self, parsed: ParsedDocument) -> list[DocumentChunk]:
        """Split a validated ParsedDocument into deterministic DocumentChunk objects."""
        meta = parsed.metadata
        sections = _split_markdown_sections(parsed.body, fallback_title=meta.document_id)

        chunks: list[DocumentChunk] = []
        chunk_index = 0
        for section in sections:
            section_slices = _chunk_section_text(
                section.content,
                max_tokens=self._max_tokens,
                overlap_tokens=self._overlap_tokens,
            )
            for slice_text in section_slices:
                content_digest = hashlib.sha256(slice_text.encode("utf-8")).hexdigest()
                chunk_id = derive_chunk_id(
                    document_id=meta.document_id,
                    version=meta.version,
                    section_path=section.section_path,
                    chunk_index=chunk_index,
                    content_digest=content_digest,
                )
                point_id = derive_point_id(chunk_id)
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        point_id=point_id,
                        document_id=meta.document_id,
                        version=meta.version,
                        status=meta.status,
                        effective_from=meta.effective_from,
                        effective_to=meta.effective_to,
                        product_model=meta.product_model,
                        doc_type=meta.doc_type,
                        section_title=section.section_title,
                        section_path=section.section_path,
                        chunk_index=chunk_index,
                        content=slice_text,
                        content_digest=content_digest,
                        token_count=estimate_token_count(slice_text),
                        sparse_encoder_version=self._encoder.version,
                    )
                )
                chunk_index += 1

        return chunks

    def load_directory(
        self,
        kb_root: Path,
        *,
        subdirs: tuple[str, ...] = ("products", "policies"),
    ) -> tuple[list[ParsedDocument], list[DocumentChunk], KnowledgeManifest]:
        """Validate, chunk, and build a deterministic manifest for all KB Markdown files."""
        root = kb_root.resolve()
        md_paths: list[Path] = []
        for subdir in subdirs:
            sub_path = root / subdir
            if sub_path.is_dir():
                md_paths.extend(sorted(sub_path.rglob("*.md")))

        # Sort deterministically by POSIX-normalized relative path across OSes.
        md_paths.sort(key=lambda p: p.relative_to(root).as_posix())

        parsed_docs: list[ParsedDocument] = []
        all_chunks: list[DocumentChunk] = []
        seen_doc_versions: set[tuple[str, str]] = set()

        for path in md_paths:
            rel_posix = path.relative_to(root).as_posix()
            raw_text = path.read_text(encoding="utf-8")
            parsed = parse_and_validate_document(raw_text, source_path=rel_posix)

            doc_version_key = (parsed.metadata.document_id, parsed.metadata.version)
            if doc_version_key in seen_doc_versions:
                raise KnowledgeValidationError(
                    rel_posix,
                    [f"duplicate_document_version:{doc_version_key[0]}@{doc_version_key[1]}"],
                )
            seen_doc_versions.add(doc_version_key)

            doc_chunks = self.chunk_document(parsed)
            parsed_docs.append(parsed)
            all_chunks.extend(doc_chunks)

        manifest = self.build_manifest(parsed_docs, all_chunks)
        return parsed_docs, all_chunks, manifest

    def build_manifest(
        self,
        parsed_docs: list[ParsedDocument],
        chunks: list[DocumentChunk],
    ) -> KnowledgeManifest:
        """Assemble a deterministic KnowledgeManifest with canonical content digest."""
        chunk_counts: dict[tuple[str, str], int] = {}
        for chunk in chunks:
            key = (chunk.document_id, chunk.version)
            chunk_counts[key] = chunk_counts.get(key, 0) + 1

        doc_entries = sorted(
            (
                ManifestDocumentEntry(
                    source_path=doc.source_path,
                    document_id=doc.metadata.document_id,
                    version=doc.metadata.version,
                    status=doc.metadata.status,
                    effective_from=doc.metadata.effective_from,
                    effective_to=doc.metadata.effective_to,
                    product_model=doc.metadata.product_model,
                    doc_type=doc.metadata.doc_type,
                    body_digest=doc.body_digest,
                    chunk_count=chunk_counts.get(
                        (doc.metadata.document_id, doc.metadata.version), 0
                    ),
                )
                for doc in parsed_docs
            ),
            key=lambda e: (e.document_id, e.version),
        )

        chunk_entries = sorted(
            (
                ManifestChunkEntry(
                    chunk_id=c.chunk_id,
                    point_id=c.point_id,
                    document_id=c.document_id,
                    version=c.version,
                    status=c.status,
                    effective_from=c.effective_from,
                    effective_to=c.effective_to,
                    product_model=c.product_model,
                    doc_type=c.doc_type,
                    section_title=c.section_title,
                    section_path=c.section_path,
                    chunk_index=c.chunk_index,
                    content_digest=c.content_digest,
                    token_count=c.token_count,
                )
                for c in chunks
            ),
            key=lambda e: (e.document_id, e.version, e.chunk_index, e.chunk_id),
        )

        digest_payload = {
            "manifest_version": MANIFEST_SCHEMA_VERSION,
            "sparse_encoder_version": self._encoder.version,
            "dictionary_digest": self._encoder.dictionary_digest,
            "stopwords_digest": self._encoder.stopwords_digest,
            "chunk_min_tokens": self._min_tokens,
            "chunk_max_tokens": self._max_tokens,
            "chunk_overlap_tokens": self._overlap_tokens,
            "documents": [entry.model_dump(mode="json") for entry in doc_entries],
            "chunks": [entry.model_dump(mode="json") for entry in chunk_entries],
        }
        canonical = json.dumps(
            digest_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        manifest_digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

        return KnowledgeManifest(
            manifest_version=MANIFEST_SCHEMA_VERSION,
            sparse_encoder_version=self._encoder.version,
            dictionary_digest=self._encoder.dictionary_digest,
            stopwords_digest=self._encoder.stopwords_digest,
            chunk_min_tokens=self._min_tokens,
            chunk_max_tokens=self._max_tokens,
            chunk_overlap_tokens=self._overlap_tokens,
            documents=doc_entries,
            chunks=chunk_entries,
            manifest_digest=manifest_digest,
        )


__all__ = [
    "DEFAULT_CHUNK_MAX_TOKENS",
    "DEFAULT_CHUNK_MIN_TOKENS",
    "DEFAULT_CHUNK_OVERLAP_TOKENS",
    "MANIFEST_SCHEMA_VERSION",
    "QDRANT_POINT_NAMESPACE",
    "SPARSE_ENCODER_VERSION",
    "DocumentChunk",
    "DocumentMetadata",
    "KnowledgeManifest",
    "KnowledgeValidationError",
    "ManifestChunkEntry",
    "ManifestDocumentEntry",
    "MarkdownKnowledgeChunker",
    "ParsedDocument",
    "derive_chunk_id",
    "derive_point_id",
    "estimate_token_count",
    "parse_and_validate_document",
]
