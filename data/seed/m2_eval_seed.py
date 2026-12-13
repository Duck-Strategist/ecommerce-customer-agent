"""Load the M2 evaluation extension after the two baseline seeds."""

import asyncio
import os
import sys

from pydantic import SecretStr
from sqlalchemy import func, select
from sqlalchemy.engine import make_url

from ecommerce_customer_agent.config import Settings, normalize_database_url
from ecommerce_customer_agent.db.m2_catalog_seed import M2_CATALOG_SKUS
from ecommerce_customer_agent.db.m2_eval_seed import seed_m2_eval_samples
from ecommerce_customer_agent.db.models.order import ProductSku
from ecommerce_customer_agent.db.seed import SEED_SKUS
from ecommerce_customer_agent.db.session import create_async_db_engine, create_session_factory


async def main() -> None:
    """Use an explicit test DSN and verify the connected database before inserting."""
    url = normalize_database_url(os.environ.get("TEST_DATABASE_URL", ""))
    if not url.startswith("postgresql+psycopg://") or not (make_url(url).database or "").endswith(
        "_test"
    ):
        raise ValueError("Set TEST_DATABASE_URL to an isolated PostgreSQL _test database")
    engine = create_async_db_engine(Settings(database_url=SecretStr(url)))
    try:
        async with create_session_factory(engine).begin() as session:
            if await session.scalar(select(func.current_database())) != make_url(url).database:
                raise ValueError("Unexpected database")
            required = {s.sku_id for s in (*SEED_SKUS, *M2_CATALOG_SKUS)}
            if not required.issubset(await session.scalars(select(ProductSku.sku_id))):
                raise ValueError("Load M1 and PR-01 seeds first")
            counts = await seed_m2_eval_samples(session)
        print("Verified M2 extension:", counts)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    try:
        asyncio.run(main())
    except Exception:
        sys.exit("M2 seed failed. Check TEST_DATABASE_URL, baseline seeds and catalog conflicts.")
