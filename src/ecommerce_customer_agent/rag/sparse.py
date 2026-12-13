"""Deterministic cross-process sparse token encoder for Qdrant Native IDF.

Implements SPEC §4.2 (C1):
- Shared by offline indexing and online querying.
- Fixed pipeline: Unicode NFKC -> lowercase -> regex protection for 3C models,
  specs, and error codes -> isolated fixed-dictionary jieba tokenization ->
  stopwords filtering -> zlib.crc32 uint32 hashing -> collision-safe TF merge,
  normalization, and ascending index sort.
- Strictly avoids Python built-in ``hash()``.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jieba

SPARSE_ENCODER_VERSION = "zh-3c-crc32-v1"

_RESOURCES_DIR = Path(__file__).resolve().parent / "resources"
DEFAULT_DICT_PATH = _RESOURCES_DIR / "dict_zh_3c_v1.txt"
DEFAULT_STOPWORDS_PATH = _RESOURCES_DIR / "stopwords_zh_3c_v1.txt"

# Protected 3C tokens: hyphenated model/spec codes (nova-x1-pro, mag-case-x1,
# pro-x100, pd-140w, usb-c, wi-fi), error codes (e04, e12, e21), spec units
# (140w, 5500mah, 256gb, 48db, 6.78, 5g, ip68), and alphanumeric model tokens.
_PROTECTED_TOKEN_RE = re.compile(
    r"(?<![a-z0-9])("
    r"[a-z0-9]+(?:-[a-z0-9]+)+"
    r"|e\d{2,4}"
    r"|ip\d{2}"
    r"|\d+(?:\.\d+)?(?:mah|gb|tb|ghz|mhz|hz|db|mm|nm|w|v|a|g)"
    r"|\d+g"
    r"|3c"
    r")(?![a-z0-9])"
)

# Keep only tokens containing at least one CJK ideograph, ASCII letter, or digit.
_VALID_TOKEN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbfa-z0-9]")

# Silence jieba's default INFO banner so subprocess stdout/stderr stay deterministic.
jieba.default_logger.setLevel(logging.WARNING)


def _sha256_file(path: Path) -> str:
    # Normalize line endings via universal-newline text read for cross-OS determinism.
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _load_stopwords(path: Path) -> frozenset[str]:
    words: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = unicodedata.normalize("NFKC", raw_line).strip().lower()
        if not line or line.startswith("#"):
            continue
        words.add(line)
    return frozenset(words)


def _crc32_uint32(token: str) -> int:
    """Return deterministic uint32 index for a UTF-8 token using zlib.crc32."""
    return zlib.crc32(token.encode("utf-8")) & 0xFFFFFFFF


@dataclass(frozen=True, slots=True)
class SparseVector:
    """Deterministic sparse vector representation ready for Qdrant SparseVector."""

    indices: tuple[int, ...]
    values: tuple[float, ...]
    encoder_version: str = SPARSE_ENCODER_VERSION

    def to_qdrant_dict(self) -> dict[str, Any]:
        """Convert to plain dict compatible with Qdrant SparseVector(indices=..., values=...)."""
        return {
            "indices": list(self.indices),
            "values": list(self.values),
        }


class SparseTokenEncoder:
    """Deterministic sparse encoder shared across offline indexing and online querying.

    Uses an isolated ``jieba.Tokenizer`` instance initialized purely in memory
    (no shared temp cache file, no mutation of global ``jieba.dt``) combined
    with a versioned fixed 3C domain dictionary and stopwords file.
    """

    def __init__(
        self,
        *,
        dict_path: Path | None = None,
        stopwords_path: Path | None = None,
        encoder_version: str = SPARSE_ENCODER_VERSION,
    ) -> None:
        self._dict_path = (dict_path or DEFAULT_DICT_PATH).resolve()
        self._stopwords_path = (stopwords_path or DEFAULT_STOPWORDS_PATH).resolve()
        self._encoder_version = encoder_version

        if not self._dict_path.is_file():
            raise FileNotFoundError(f"Sparse encoder dictionary not found: {self._dict_path}")
        if not self._stopwords_path.is_file():
            raise FileNotFoundError(f"Sparse encoder stopwords not found: {self._stopwords_path}")

        self._dictionary_digest = _sha256_file(self._dict_path)
        self._stopwords_digest = _sha256_file(self._stopwords_path)
        self._stopwords = _load_stopwords(self._stopwords_path)
        self._tokenizer = self._build_isolated_tokenizer(self._dict_path)

    @staticmethod
    def _build_isolated_tokenizer(user_dict_path: Path) -> jieba.Tokenizer:
        tokenizer = jieba.Tokenizer()
        # Load pinned jieba base dictionary strictly in memory to avoid
        # cross-process cache file races in parallel CI/subprocess runs.
        with tokenizer.get_dict_file() as base_dict_file:
            tokenizer.FREQ, tokenizer.total = tokenizer.gen_pfdict(base_dict_file)
        tokenizer.initialized = True

        # Load versioned 3C domain dictionary (ignoring comment/blank lines).
        for raw_line in user_dict_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            word = unicodedata.normalize("NFKC", parts[0]).lower()
            freq = int(parts[1]) if len(parts) >= 2 else None
            tag = parts[2] if len(parts) >= 3 else None
            tokenizer.add_word(word, freq=freq, tag=tag)
        return tokenizer

    @property
    def version(self) -> str:
        return self._encoder_version

    @property
    def dictionary_digest(self) -> str:
        return self._dictionary_digest

    @property
    def stopwords_digest(self) -> str:
        return self._stopwords_digest

    def normalize(self, text: str) -> str:
        """Apply fixed Unicode NFKC normalization and lowercasing."""
        return unicodedata.normalize("NFKC", text).lower()

    def tokenize(self, text: str) -> list[str]:
        """Run deterministic normalization, 3C regex protection, jieba cut, and stopword filter."""
        if not text:
            return []

        normalized = self.normalize(text)
        tokens: list[str] = []
        cursor = 0

        for match in _PROTECTED_TOKEN_RE.finditer(normalized):
            start, end = match.span()
            if start > cursor:
                self._cut_unprotected_segment(normalized[cursor:start], tokens)
            protected = match.group(1).strip()
            if protected and protected not in self._stopwords:
                tokens.append(protected)
            cursor = end

        if cursor < len(normalized):
            self._cut_unprotected_segment(normalized[cursor:], tokens)

        return tokens

    def _cut_unprotected_segment(self, segment: str, out: list[str]) -> None:
        if not segment.strip():
            return
        # HMM=False keeps segmentation 100% anchored to the fixed dictionary.
        for raw_token in self._tokenizer.lcut(segment, cut_all=False, HMM=False):
            token = raw_token.strip()
            if not token:
                continue
            if not _VALID_TOKEN_RE.search(token):
                continue
            if token in self._stopwords:
                continue
            out.append(token)

    def hash_token(self, token: str) -> int:
        """Deterministically hash a normalized token to a uint32 index via zlib.crc32."""
        return _crc32_uint32(token)

    def encode_tokens(self, tokens: list[str]) -> SparseVector:
        """Hash tokens, merge colliding CRC32 indices by summing TF, normalize, and sort."""
        if not tokens:
            return SparseVector(indices=(), values=(), encoder_version=self._encoder_version)

        total_tokens = len(tokens)
        index_counts: Counter[int] = Counter()
        for token in tokens:
            index_counts[self.hash_token(token)] += 1

        sorted_items = sorted(index_counts.items(), key=lambda item: item[0])
        indices = tuple(idx for idx, _ in sorted_items)
        values = tuple(count / total_tokens for _, count in sorted_items)
        return SparseVector(
            indices=indices,
            values=values,
            encoder_version=self._encoder_version,
        )

    def encode(self, text: str) -> SparseVector:
        """Encode raw text into a deterministic normalized-TF SparseVector."""
        return self.encode_tokens(self.tokenize(text))

    def encode_document(self, text: str) -> SparseVector:
        """Offline indexing entry point (shares exact pipeline with online querying)."""
        return self.encode(text)

    def encode_query(self, text: str) -> SparseVector:
        """Online querying entry point (shares exact pipeline with offline indexing)."""
        return self.encode(text)


_DEFAULT_ENCODER: SparseTokenEncoder | None = None


def get_default_sparse_encoder() -> SparseTokenEncoder:
    """Return a lazily initialized process-local singleton SparseTokenEncoder."""
    global _DEFAULT_ENCODER
    if _DEFAULT_ENCODER is None:
        _DEFAULT_ENCODER = SparseTokenEncoder()
    return _DEFAULT_ENCODER
