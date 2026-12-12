"""Real PostgreSQL 16 integration tests for PR-02 users table & encrypted seed."""

from __future__ import annotations

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError, ProgrammingError
from sqlalchemy.ext.asyncio import AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.personas import DEMO_PERSONAS
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.models.user import User
from ecommerce_customer_agent.db.seed import seed_users


async def test_seed_users_is_idempotent_and_encrypts_addresses(
    test_settings: Settings,
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
) -> None:
    cipher = AddressCipher.from_settings(test_settings)

    try:
        # Running seed twice must be completely idempotent
        count_first = await seed_users(app_db_session, cipher)
        count_second = await seed_users(app_db_session, cipher)
        assert count_first == 2
        assert count_second == 2

        rows = (
            (
                await app_db_session.execute(
                    select(User)
                    .where(User.user_id.in_(["USER-A", "USER-B"]))
                    .order_by(User.user_id)
                )
            )
            .scalars()
            .all()
        )
        assert [row.user_id for row in rows] == ["USER-A", "USER-B"]

        expected_by_id = {
            DEMO_PERSONAS["customer_a"].user_id: DEMO_PERSONAS["customer_a"],
            DEMO_PERSONAS["customer_b"].user_id: DEMO_PERSONAS["customer_b"],
        }
        for row in rows:
            persona = expected_by_id[row.user_id]
            assert row.tier == persona.tier
            assert row.created_at.tzinfo is not None
            # Stored column MUST be ciphertext, never plaintext
            assert AddressCipher.is_encrypted(row.default_address)
            assert persona.seed_default_address is not None
            assert persona.seed_default_address not in row.default_address
            assert cipher.decrypt(row.default_address) == persona.seed_default_address

        # Tier check constraint rejects invalid values
        app_db_session.add(
            User(
                user_id="USER-INVALID-TIER",
                name="Bad Tier",
                tier="platinum",
                default_address=cipher.encrypt("上海市静安区测试路1号"),
            )
        )
        with pytest.raises(IntegrityError):
            await app_db_session.commit()
        await app_db_session.rollback()

        # Restricted application role cannot DELETE or TRUNCATE users
        with pytest.raises(ProgrammingError):
            await app_db_session.execute(text("DELETE FROM users WHERE user_id = 'USER-A'"))
        await app_db_session.rollback()
    finally:
        await migration_db_session.execute(
            text("DELETE FROM users WHERE user_id IN ('USER-A', 'USER-B', 'USER-INVALID-TIER')")
        )
        await migration_db_session.commit()
