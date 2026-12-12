"""Idempotent M1 seed routines (PR-02: synthetic customers with encrypted addresses)."""

from __future__ import annotations

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.personas import get_customer_personas
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.user import User
from ecommerce_customer_agent.db.session import (
    create_async_db_engine,
    create_session_factory,
)


async def seed_users(session: AsyncSession, cipher: AddressCipher) -> int:
    """Idempotently upsert synthetic customer A and B with encrypted addresses."""
    customers = get_customer_personas()
    for persona in customers:
        if persona.tier is None or persona.seed_default_address is None:
            raise ValueError(f"Customer persona {persona.persona_id!r} missing tier or address")

        encrypted_address = cipher.encrypt(persona.seed_default_address)
        stmt = (
            pg_insert(User)
            .values(
                user_id=persona.user_id,
                name=persona.display_name,
                tier=persona.tier,
                default_address=encrypted_address,
            )
            .on_conflict_do_update(
                index_elements=[User.user_id],
                set_={
                    "name": persona.display_name,
                    "tier": persona.tier,
                    "default_address": encrypted_address,
                },
            )
        )
        await session.execute(stmt)

    await session.commit()
    return len(customers)


async def run_seed(settings: Settings | None = None) -> int:
    """Run idempotent M1 user seed against the configured PostgreSQL database."""
    resolved = settings or Settings()
    cipher = AddressCipher.from_settings(resolved)
    engine = create_async_db_engine(resolved)
    try:
        factory = create_session_factory(engine)
        async with factory() as session:
            return await seed_users(session, cipher)
    finally:
        await engine.dispose()
