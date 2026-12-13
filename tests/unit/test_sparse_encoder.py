"""Unit tests for deterministic cross-process SparseTokenEncoder (M2-02)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from ecommerce_customer_agent.rag.sparse import (
    SPARSE_ENCODER_VERSION,
    SparseTokenEncoder,
    SparseVector,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_encoder_subprocess(*, text: str, hash_seed: str, mode: str) -> dict[str, object]:
    """Invoke SparseTokenEncoder in an isolated child process with a fixed PYTHONHASHSEED."""
    code = (
        "import json, sys; "
        "from ecommerce_customer_agent.rag.sparse import SparseTokenEncoder; "
        "enc = SparseTokenEncoder(); "
        "text = sys.argv[1]; "
        "mode = sys.argv[2]; "
        "vec = enc.encode_document(text) if mode == 'offline' else enc.encode_query(text); "
        "print(json.dumps({"
        "'indices': list(vec.indices), "
        "'values': list(vec.values), "
        "'version': vec.encoder_version"
        "}))"
    )
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = hash_seed
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code, text, mode],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    loaded: dict[str, object] = json.loads(proc.stdout.strip())
    return loaded


def test_cross_process_determinism_across_hash_seeds_and_paths() -> None:
    """Offline indexing and online querying must match exactly across PYTHONHASHSEED values."""
    sample = "星辰 NOVA-X1-PRO 使用 PD-140W 充电时报错 E04，搭配 MAG-CASE-X1 磁吸保护壳排查步骤"

    offline_seed_1 = _run_encoder_subprocess(text=sample, hash_seed="1", mode="offline")
    online_seed_1 = _run_encoder_subprocess(text=sample, hash_seed="1", mode="online")
    offline_seed_42 = _run_encoder_subprocess(text=sample, hash_seed="42", mode="offline")
    online_seed_999 = _run_encoder_subprocess(text=sample, hash_seed="999999", mode="online")

    assert offline_seed_1["version"] == SPARSE_ENCODER_VERSION
    assert offline_seed_1 == online_seed_1
    assert offline_seed_1 == offline_seed_42
    assert offline_seed_1 == online_seed_999

    indices = offline_seed_1["indices"]
    values = offline_seed_1["values"]
    assert isinstance(indices, list) and len(indices) > 0
    assert isinstance(values, list) and len(values) == len(indices)
    assert indices == sorted(set(indices))
    assert all(0 <= idx <= 0xFFFFFFFF for idx in indices)
    assert sum(values) == pytest.approx(1.0)


def test_nfkc_fullwidth_case_folding_and_3c_token_protection() -> None:
    """Full-width chars, uppercase, hyphens, and 3C codes normalize identically."""
    encoder = SparseTokenEncoder()

    ascii_text = "nova-x1-pro pd-140w pro-x100 mag-case-x1 e04 充电温度保护"
    fullwidth_upper = (
        "ＮＯＶＡ－Ｘ１－ＰＲＯ　ＰＤ－１４０Ｗ　ＰＲＯ－Ｘ１００　"
        "ＭＡＧ－ＣＡＳＥ－Ｘ１　Ｅ０４　充电温度保护"
    )

    tokens_ascii = encoder.tokenize(ascii_text)
    tokens_full = encoder.tokenize(fullwidth_upper)

    assert tokens_ascii == tokens_full
    for protected in ("nova-x1-pro", "pd-140w", "pro-x100", "mag-case-x1", "e04"):
        assert protected in tokens_ascii

    vec_ascii = encoder.encode_document(ascii_text)
    vec_full = encoder.encode_query(fullwidth_upper)
    assert vec_ascii == vec_full

    e04_idx = zlib.crc32(b"e04") & 0xFFFFFFFF
    assert e04_idx in vec_ascii.indices


def test_duplicate_tokens_normalize_tf_and_sort_indices() -> None:
    """Repeated tokens merge cleanly into normalized TF with ascending uint32 indices."""
    encoder = SparseTokenEncoder()
    vec = encoder.encode("E04 E04 E04 NOVA-X1-PRO")

    e04_idx = zlib.crc32(b"e04") & 0xFFFFFFFF
    nova_idx = zlib.crc32(b"nova-x1-pro") & 0xFFFFFFFF
    expected = sorted([(e04_idx, 0.75), (nova_idx, 0.25)], key=lambda item: item[0])

    assert vec.indices == tuple(idx for idx, _ in expected)
    assert vec.values == pytest.approx(tuple(val for _, val in expected))
    assert sum(vec.values) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "empty_or_noise",
    [
        "",
        "   \t\n  ",
        "！？，。……——（）",
        "的 了 在 是 请问 一下 怎么",
    ],
)
def test_empty_and_stopword_only_inputs_return_empty_vector(empty_or_noise: str) -> None:
    encoder = SparseTokenEncoder()
    vec = encoder.encode(empty_or_noise)
    assert vec == SparseVector(indices=(), values=(), encoder_version=SPARSE_ENCODER_VERSION)
    assert vec.to_qdrant_dict() == {"indices": [], "values": []}


def test_simulated_crc32_hash_collision_merges_tf_deterministically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When two distinct tokens collide on the same uint32 index, TFs sum deterministically."""
    encoder = SparseTokenEncoder()
    forced_index = 123456789

    def colliding_hash(token: str) -> int:
        if token in {"nova-x1-pro", "mag-case-x1"}:
            return forced_index
        return zlib.crc32(token.encode("utf-8")) & 0xFFFFFFFF

    monkeypatch.setattr(encoder, "hash_token", colliding_hash)

    vec = encoder.encode("NOVA-X1-PRO MAG-CASE-X1 E04 E04")
    e04_idx = zlib.crc32(b"e04") & 0xFFFFFFFF
    expected = sorted([(forced_index, 0.5), (e04_idx, 0.5)], key=lambda item: item[0])

    assert vec.indices == tuple(idx for idx, _ in expected)
    assert vec.values == pytest.approx(tuple(val for _, val in expected))
    assert len(vec.indices) == 2
    assert sum(vec.values) == pytest.approx(1.0)


def test_resource_digests_are_invariant_to_crlf_vs_lf(tmp_path: Path) -> None:
    """CRLF and LF copies of the same dictionary/stopwords yield identical digests."""
    dict_lf = tmp_path / "dict_lf.txt"
    dict_crlf = tmp_path / "dict_crlf.txt"
    stop_lf = tmp_path / "stop_lf.txt"
    stop_crlf = tmp_path / "stop_crlf.txt"

    dict_content = "超级快充 5000 n\n磁吸保护壳 5000 n\n"
    stop_content = "的\n了\n请问\n"

    dict_lf.write_bytes(dict_content.encode("utf-8"))
    dict_crlf.write_bytes(dict_content.replace("\n", "\r\n").encode("utf-8"))
    stop_lf.write_bytes(stop_content.encode("utf-8"))
    stop_crlf.write_bytes(stop_content.replace("\n", "\r\n").encode("utf-8"))

    enc_lf = SparseTokenEncoder(dict_path=dict_lf, stopwords_path=stop_lf)
    enc_crlf = SparseTokenEncoder(dict_path=dict_crlf, stopwords_path=stop_crlf)

    assert enc_lf.dictionary_digest == enc_crlf.dictionary_digest
    assert enc_lf.stopwords_digest == enc_crlf.stopwords_digest
