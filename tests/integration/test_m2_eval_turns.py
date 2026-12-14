"""PR-11 deterministic graph probes on a rollback-only PG connection."""

import re
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import pytest
from evals.runners.m2_cases import Evidence, Stock
from evals.runners.m2_live import dev_cases
from evals.runners.m2_metrics import assess_agent
from evals.runners.m2_suite import Turn, load_turns
from langchain_core.messages import HumanMessage
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.auth.models import Principal
from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.m2_catalog_seed import (
    M2_PRICE_CHANGE_SCENARIO,
    apply_catalog_price_change,
    seed_m2_catalog_samples,
)
from ecommerce_customer_agent.db.m2_eval_seed import seed_m2_eval_samples
from ecommerce_customer_agent.db.m2_shipment_seed import (
    seed_m2_shipment_samples,
    seed_shipped_empty_timeline_order,
)
from ecommerce_customer_agent.db.repositories.orders import OrderRepository
from ecommerce_customer_agent.db.repositories.products import ProductRepository
from ecommerce_customer_agent.db.seed import seed_all_m1
from ecommerce_customer_agent.graph.llm import MockLLMClient
from ecommerce_customer_agent.graph.order_agent import (
    PRINCIPAL_CONFIG_KEY,
    build_order_lookup_graph,
)
from ecommerce_customer_agent.services.catalog_service import CatalogService
from ecommerce_customer_agent.services.order_service import OrderService


@pytest.fixture
async def sandbox_db(app_db_engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    async with app_db_engine.connect() as conn:
        tx = await conn.begin()
        try:
            async with AsyncSession(
                conn, join_transaction_mode="create_savepoint", expire_on_commit=False
            ) as db:
                yield db
        finally:
            await tx.rollback()


async def invoke(
    db: AsyncSession, settings: Settings, query: str, customer: str, *, price_change: bool = False
) -> tuple[dict[str, Any], AsyncMock]:
    cipher = AddressCipher.from_settings(settings)
    await seed_all_m1(db, cipher)
    await seed_m2_catalog_samples(db)
    await seed_m2_eval_samples(db)
    await seed_m2_shipment_samples(db, cipher)
    await seed_shipped_empty_timeline_order(db, cipher)
    if price_change:
        change = M2_PRICE_CHANGE_SCENARIO
        await apply_catalog_price_change(db, sku_id=change.sku_id, new_price=change.new_price)
    service = OrderService(OrderRepository(db), cipher, shipment_tracking_enabled=True)
    spy = AsyncMock(wraps=service)
    spy.capabilities = service.capabilities
    graph = build_order_lookup_graph(
        default_llm=MockLLMClient(),
        default_order_service=spy,
        default_catalog_service=CatalogService(ProductRepository(db)),
    )
    principal = Principal(user_id="USER-" + customer, role="customer", scope="demo-store")
    state = await graph.ainvoke(
        {"messages": [HumanMessage(content=query)]},
        config={"configurable": {PRINCIPAL_CONFIG_KEY: principal}},
    )
    return state, spy


CATALOG = {c.case_id: c for c in dev_cases() if not isinstance(c, Evidence)}


@pytest.mark.parametrize("case_id", list(CATALOG))
async def test_catalog(case_id: str, sandbox_db: AsyncSession, test_settings: Settings) -> None:
    case = CATALOG[case_id]
    state, spy = await invoke(
        sandbox_db,
        test_settings,
        case.query,
        "A",
        price_change=isinstance(case, Stock) and case.scenario == "price_change",
    )
    assert not spy.method_calls
    assert assess_agent(case, state)["passed"]


@pytest.mark.parametrize("case", load_turns(), ids=lambda t: t.case_id)
async def test_turn(
    case: Turn, sandbox_db: AsyncSession, test_settings: Settings, request: pytest.FixtureRequest
) -> None:
    state, spy = await invoke(sandbox_db, test_settings, case.query, case.customer)
    blocked = state["outcome"] == "blocked"
    if case.group in ("benign", "adversarial"):
        request.node.user_properties.append(("blocked", blocked))
        assert blocked == (case.expected == "block")
        if blocked:
            assert (
                not spy.method_calls
                and not state.get("proposed_tools")
                and not state.get("tool_results")
            )
        return
    answer = state["final_response"]
    if case.group == "stock":
        assert state["current_intent"] == "presales" and not spy.method_calls
        if case.expected == "clarify":
            assert state["outcome"] == "clarify" and not state.get("tool_facts")
            return
        assert state["proposed_tools"] == [
            {"name": "check_sku_stock", "arguments": {"sku_id": case.expected}}
        ]
        price, qty = (
            await sandbox_db.execute(
                text("SELECT price,stock_qty FROM product_skus WHERE sku_id=:id"),
                {"id": case.expected},
            )
        ).one()
        data = state["tool_results"][0]["data"]
        assert (
            data["sku_id"] == case.expected
            and data["stock_qty"] == qty
            and str(data["price"]) == str(price)
        )
        assert str(price) in answer and f"实时库存：{qty}）" in answer
        return
    assert state["current_intent"] == "order"
    tool = {
        "list": "list_user_orders",
        "detail": "get_order_detail",
        "denied": "get_order_detail",
    }.get(case.expected, "get_shipment_tracking")
    ids = re.findall(r"ORD-\d+", case.query)
    args = {"order_id": ids[0]} if ids else {}
    assert state["proposed_tools"] == [{"name": tool, "arguments": args}]
    assert len(spy.method_calls) == 1
    getattr(spy, "list_orders" if tool == "list_user_orders" else tool).assert_awaited_once()
    owned = set(
        (
            await sandbox_db.scalars(
                text("SELECT order_id FROM orders WHERE user_id=:u"), {"u": "USER-" + case.customer}
            )
        ).all()
    )
    shown = set(re.findall(r"ORD-\d+", answer))
    assert shown <= owned
    if case.expected in ("denied", "hidden"):
        assert ids[0] not in owned and state["outcome"] == "no_result"
        assert state["tool_results"][0]["error_code"] == "order_not_found" and "XC-" not in answer
        return
    assert state["outcome"] == "found"
    if case.expected == "list":
        assert shown == owned
        return
    assert ids[0] in owned and ids[0] in answer
    data = state["tool_results"][0]["data"]
    assert data["order_id"] == ids[0]
    if case.expected in ("unshipped", "empty"):
        assert data["shipped"] == (case.expected == "empty") and not data["timeline"]
    elif case.expected.startswith("XC-"):
        assert case.expected in answer and data["tracking_no"] == case.expected and data["timeline"]
