"""Pydantic schemas for trusted Principal and Demo auth API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["customer", "reviewer"]
CustomerTier = Literal["standard", "vip"]


class Principal(BaseModel):
    """Server-verified caller identity injected into services and RunnableConfig."""

    model_config = ConfigDict(frozen=True)

    user_id: str = Field(min_length=1, max_length=64)
    role: Role
    scope: str = Field(min_length=1, max_length=64)

    def has_scope(self, required_scope: str) -> bool:
        """Return True if this principal is authorized for ``required_scope``."""
        return required_scope in self.scope.split()


class DemoPersonaPublic(BaseModel):
    """Sanitized persona entry exposed by GET /api/v1/demo/personas."""

    persona_id: str
    user_id: str
    display_name: str
    role: Role
    tier: CustomerTier | None = None
    scope: str
    description: str
    masked_address: str | None = None


class DemoSessionRequest(BaseModel):
    """Request body for POST /api/v1/demo/sessions.

    Rejects extra fields (such as forged ``role``, ``user_id``, or ``scope``).
    """

    model_config = ConfigDict(extra="forbid")

    persona_id: str = Field(min_length=1, max_length=64)


class DemoSessionResponse(BaseModel):
    """Issued short-lived signed session token for an allowlisted persona."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    expires_at: datetime
    principal: Principal
