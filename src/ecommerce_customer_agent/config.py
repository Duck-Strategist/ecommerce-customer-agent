"""Application configuration using Pydantic Settings."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_PG_IDENTIFIER_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_COLLECTION_PREFIX_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$")


def normalize_database_url(url: str) -> str:
    """Normalize PostgreSQL URLs to SQLAlchemy psycopg 3 async/sync dialect.

    Preserves compatibility with legacy ``postgresql+asyncpg://`` URLs in
    existing ``.env`` files while locking the runtime driver to psycopg 3.
    """
    stripped = url.strip()
    if stripped.startswith("postgresql+asyncpg://"):
        return "postgresql+psycopg://" + stripped.removeprefix("postgresql+asyncpg://")
    if stripped.startswith("postgresql://"):
        return "postgresql+psycopg://" + stripped.removeprefix("postgresql://")
    if stripped.startswith("postgres://"):
        return "postgresql+psycopg://" + stripped.removeprefix("postgres://")
    return stripped


class Settings(BaseSettings):
    """Runtime settings for ecommerce-customer-agent (M1 baseline)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Runtime
    app_env: Literal["dev", "demo", "prod"] = "dev"
    log_level: str = "INFO"

    # PostgreSQL 16 (role separation: application role vs migration role)
    database_url: SecretStr = Field(
        default=SecretStr(
            "postgresql+psycopg://eca_app:eca_app_dev_password@localhost:5432/ecommerce_agent"
        )
    )
    migration_database_url: SecretStr | None = None
    db_app_role: str = "eca_app"
    db_pool_size: int = Field(default=5, ge=1, le=100)
    db_max_overflow: int = Field(default=10, ge=0, le=100)
    db_pool_timeout: float = Field(default=10.0, gt=0.0)
    db_healthcheck_timeout: float = Field(default=3.0, gt=0.0)

    # OpenAI-compatible LLM (M1; CI uses Mock LLM)
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_api_key: SecretStr = Field(default=SecretStr("replace_with_your_llm_api_key"))
    llm_fast_model: str = "deepseek-chat"
    llm_main_model: str = "deepseek-chat"

    # Auth & Security Secrets (local placeholders only)
    auth_token_secret: SecretStr = Field(
        default=SecretStr("replace_with_random_32_byte_hex_token_secret")
    )
    auth_token_ttl_seconds: int = Field(default=1800, ge=60, le=86400)
    hmac_signing_secret: SecretStr = Field(
        default=SecretStr("replace_with_random_32_byte_hex_hmac_secret")
    )
    # Dedicated Fernet key for decryptable encrypted storage of restricted addresses
    address_encryption_key: SecretStr = Field(
        default=SecretStr("MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY=")
    )
    # Formal identity provider issuer (required in APP_ENV=prod; unset in dev/demo)
    prod_auth_issuer: str | None = None

    # M2 Hybrid RAG & Qdrant (disabled by default so M1 PG-only startup stays intact)
    rag_enabled: bool = False
    # M2 PR-07 Order shipment tracking capability (disabled by default to preserve M1 contracts)
    shipment_tracking_enabled: bool = False
    # M2 PR-08 Customer confirmation TTL & policy version (SPEC §5.3: default 10 minutes)
    confirmation_ttl_seconds: int = Field(default=600, ge=60, le=3600)
    address_change_policy_version: str = "2026.12.v1"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_timeout: float = Field(default=10.0, gt=0.0)
    qdrant_healthcheck_timeout: float = Field(default=3.0, gt=0.0)
    qdrant_collection_prefix: str = "eca_kb"

    # Dense Embedding & Rerank Providers (SPEC §4.2: SiliconFlow defaults)
    embedding_provider: str = "siliconflow"
    embedding_model: str = "BAAI/bge-m3"
    embedding_vector_dim: int = Field(default=1024, ge=1, le=8192)
    rerank_provider: str = "siliconflow"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    sparse_encoder_version: str = "zh-3c-crc32-v1"

    siliconflow_base_url: str = "https://api.siliconflow.cn/v1"
    siliconflow_api_key: SecretStr = Field(
        default=SecretStr("replace_with_your_siliconflow_api_key")
    )
    siliconflow_timeout: float = Field(default=15.0, gt=0.0)
    rag_rerank_score_threshold: float = Field(default=0.35, ge=0.0, le=1.0)

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        normalized = value.strip().upper()
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if normalized not in allowed:
            raise ValueError(f"Unsupported LOG_LEVEL: {value!r}")
        return normalized

    @field_validator("db_app_role")
    @classmethod
    def _validate_db_app_role(cls, value: str) -> str:
        if not _PG_IDENTIFIER_RE.match(value):
            raise ValueError("db_app_role must be a valid lowercase PostgreSQL identifier")
        return value

    @field_validator("qdrant_collection_prefix")
    @classmethod
    def _validate_qdrant_collection_prefix(cls, value: str) -> str:
        stripped = value.strip()
        if not _COLLECTION_PREFIX_RE.match(stripped):
            raise ValueError(
                "qdrant_collection_prefix must start with an alphanumeric character "
                "and contain only ASCII letters, digits, '_' or '-' (max 48 chars)"
            )
        return stripped

    @field_validator(
        "embedding_provider",
        "embedding_model",
        "rerank_provider",
        "rerank_model",
        "sparse_encoder_version",
        "qdrant_url",
        "siliconflow_base_url",
    )
    @classmethod
    def _validate_non_empty_rag_str(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("RAG configuration string fields must not be empty")
        return stripped

    @property
    def sqlalchemy_database_url(self) -> str:
        """Normalized SQLAlchemy URL for the application runtime role."""
        return normalize_database_url(self.database_url.get_secret_value())

    @property
    def sqlalchemy_migration_database_url(self) -> str:
        """Normalized SQLAlchemy URL for Alembic migrations."""
        source = (
            self.migration_database_url.get_secret_value()
            if self.migration_database_url is not None
            else self.database_url.get_secret_value()
        )
        return normalize_database_url(source)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
