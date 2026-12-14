"""Real PG16: check seed invariants without calling the implementation's scoring logic."""

from datetime import UTC, datetime
from decimal import Decimal

import pytest
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.m3_eval_seed import seed_m3
from ecommerce_customer_agent.db.seed import seed_all_m1
from tests.integration._db_cleanup import cleanup_m1_test_tables


@pytest.mark.parametrize(
    "scenario,count",
    [
        ("r4-one", 1),
        ("r4-two", 2),
        ("r4-three", 3),
        ("combined", 2),
        ("activation", 0),
        ("snapshot", 0),
        ("library", None),
    ],
)
async def test_seed_and_replay(
    app_db_session: AsyncSession,
    migration_db_session: AsyncSession,
    test_settings: Settings,
    scenario: str,
    count: int | None,
) -> None:
    db = make_url(test_settings.sqlalchemy_database_url).database
    assert db
    s = app_db_session
    cipher = AddressCipher.from_settings(test_settings)
    await cleanup_m1_test_tables(migration_db_session)
    try:
        await seed_all_m1(migration_db_session, cipher)
        baseline = (await s.execute(text("select * from orders order by order_id"))).all()
        anchor = await seed_m3(s, cipher, scenario, database=db)
        await s.commit()
        await seed_m3(s, cipher, scenario, database=db, anchor=anchor)
        await s.commit()
        assert (
            baseline
            == (
                await s.execute(
                    text(
                        "select * from orders where order_id not like 'ORD-M3-%' order by order_id"
                    )
                )
            ).all()
        )
        assert not (
            await s.execute(
                text("""
            select o.order_id from orders o join order_items i using(order_id)
            group by o.order_id having sum(i.quantity*i.unit_price)<>o.total_amount
            or not bool_and(o.shipping_address like 'enc:v1:%')
        """)
            )
        ).all()
        assert not await s.scalar(
            text("""
            select count(*) from after_sales_tickets t join order_items i using(order_item_id)
            join orders o on o.order_id=i.order_id
            where t.user_id<>o.user_id or t.order_id<>i.order_id or
            t.refund_amount<>(case when t.ticket_type in ('exchange','warranty')
                          then 0 else i.quantity*i.unit_price end)
        """)
        )
        for table in (
            "risk_assessments",
            "approval_requests",
            "approval_decisions",
            "audit_logs",
            "messages",
            "user_confirmations",
            "thread_execution_leases",
        ):
            assert await s.scalar(text(f"select count(*) from {table}")) == 0
        if count is not None:
            assert (
                await s.scalar(
                    text("""
                select count(distinct action_id) from after_sales_tickets
                where user_id='USER-A' and ticket_type in ('refund','return_refund')
                and created_at>:t - interval '720 hours' and created_at<=:t
            """),
                    {"t": anchor},
                )
                == count
            )
        if scenario == "library":
            assert (
                await s.execute(
                    text("""
                select (select count(*) from users),
                       (select count(*) from orders where order_id like 'ORD-M3-%'),
                       (select count(*) from order_items where order_id like 'ORD-M3-%'),
                       (select count(*) from after_sales_tickets)
            """)
                )
            ).one() == (8, 50, 71, 29)
            assert (
                await s.scalars(
                    text("""
                select unit_price from order_items where order_id='ORD-M3-R1-BOUNDARY'
                order by unit_price
            """)
                )
            ).all() == [Decimal(x) for x in ("499.99", "500.00", "500.01")]
            assert (
                await s.execute(
                    text("""
                select is_opened,is_activated from order_items where order_id='ORD-M3-LOW-ACT'
                order by is_activated
            """)
                )
            ).all() == [(True, False), (True, True)]
            assert (
                await s.scalars(
                    text("""
                select (:t at time zone 'Asia/Shanghai')::date -
                       (delivered_at at time zone 'Asia/Shanghai')::date from orders
                where order_id in ('ORD-M3-D7','ORD-M3-D8','ORD-M3-D15','ORD-M3-D16')
                order by 1
            """),
                    {"t": anchor},
                )
            ).all() == [7, 8, 15, 16]
        if scenario in {"library", "snapshot"}:
            assert (
                await s.execute(
                    text("""
              select count(*), count(*) filter(where h.created_at>=:t - interval '90 days')
              from handoff_tickets h join conversations c using(conversation_id,thread_id,user_id)
            """),
                    {"t": anchor},
                )
            ).one() == (6, 3)
    finally:
        await s.close()
        await cleanup_m1_test_tables(migration_db_session)


async def test_conflict_is_atomic(
    app_db_session: AsyncSession, migration_db_session: AsyncSession, test_settings: Settings
) -> None:
    s = app_db_session
    db = make_url(test_settings.sqlalchemy_database_url).database
    assert db
    cipher = AddressCipher.from_settings(test_settings)
    await cleanup_m1_test_tables(migration_db_session)
    try:
        await seed_all_m1(migration_db_session, cipher)
        for name in ("live", "incorrect_test"):
            with pytest.raises(ValueError, match="isolated"):
                await seed_m3(s, cipher, "library", database=name)
        ref = datetime(2026, 12, 12, 16, 1, tzinfo=UTC)
        await seed_m3(s, cipher, "amount", database=db, anchor=ref)
        await s.execute(
            text("update orders set user_id='USER-B' where order_id='ORD-M3-R1-BOUNDARY'")
        )
        await s.commit()
        with pytest.raises(ValueError, match="conflict"):
            async with s.begin():
                await seed_m3(s, cipher, "library", database=db, anchor=ref)
        assert not await s.scalar(
            text("select count(*) from orders where order_id='ORD-M3-LOW-ACT'")
        )
        assert await s.scalar(text("select count(*) from users")) == 2
    finally:
        await s.close()
        await cleanup_m1_test_tables(migration_db_session)
