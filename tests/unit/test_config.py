"""Unit tests for configuration loading and URL normalization."""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from ecommerce_customer_agent.config import Settings, normalize_database_url


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "postgresql+asyncpg://eca:secret@localhost:5432/ecommerce_agent",
            "postgresql+psycopg://eca:secret@localhost:5432/ecommerce_agent",
        ),
        (
            "postgresql://eca:secret@localhost:5432/ecommerce_agent",
            "postgresql+psycopg://eca:secret@localhost:5432/ecommerce_agent",
        ),
        (
            "postgres://eca:secret@localhost:5432/ecommerce_agent",
            "postgresql+psycopg://eca:secret@localhost:5432/ecommerce_agent",
        ),
        (
            "postgresql+psycopg://eca_app:secret@localhost:5432/ecommerce_agent",
            "postgresql+psycopg://eca_app:secret@localhost:5432/ecommerce_agent",
        ),
    ],
)
def test_normalize_database_url(raw: str, expected: str) -> None:
    assert normalize_database_url(raw) == expected


def test_settings_migration_url_falls_back_to_database_url() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=SecretStr("postgresql+asyncpg://eca:pwd@localhost:5432/db"),
        migration_database_url=None,
    )
    assert settings.sqlalchemy_database_url == "postgresql+psycopg://eca:pwd@localhost:5432/db"
    assert (
        settings.sqlalchemy_migration_database_url
        == "postgresql+psycopg://eca:pwd@localhost:5432/db"
    )
    # SecretStr repr must never leak raw credentials
    assert "pwd" not in repr(settings)


def test_settings_rejects_invalid_db_app_role() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, db_app_role="eca_app; DROP TABLE audit_logs;--")  # type: ignore[call-arg]


def test_settings_rejects_invalid_log_level() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="VERBOSE")  # type: ignore[call-arg]


def test_settings_rag_defaults_and_secret_redaction() -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        qdrant_api_key=SecretStr("qdrant_secret_token_999"),
        siliconflow_api_key=SecretStr("sk-siliconflow-secret-999"),
    )
    assert settings.rag_enabled is False
    assert settings.embedding_provider == "siliconflow"
    assert settings.embedding_model == "BAAI/bge-m3"
    assert settings.embedding_vector_dim == 1024
    assert settings.rerank_provider == "siliconflow"
    assert settings.rerank_model == "BAAI/bge-reranker-v2-m3"
    assert settings.sparse_encoder_version == "zh-3c-crc32-v1"
    assert "qdrant_secret_token_999" not in repr(settings)
    assert "sk-siliconflow-secret-999" not in repr(settings)


def test_settings_rejects_invalid_qdrant_collection_prefix() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, qdrant_collection_prefix="bad/prefix!")  # type: ignore[call-arg]


def test_settings_rejects_blank_rag_model_name() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, embedding_model="   ")  # type: ignore[call-arg]
