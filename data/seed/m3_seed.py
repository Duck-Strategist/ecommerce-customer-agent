"""Load exactly one M3 scenario after M1, using only the explicit test DSN."""

import argparse
import asyncio
import os
import sys
from datetime import datetime

from pydantic import SecretStr
from sqlalchemy.engine import make_url

from ecommerce_customer_agent.auth.crypto import AddressCipher
from ecommerce_customer_agent.config import Settings, normalize_database_url
from ecommerce_customer_agent.db.m3_eval_seed import GROUPS, SAMPLES, VERSION, seed_m3
from ecommerce_customer_agent.db.session import create_async_db_engine, create_session_factory


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True, choices=sorted(SAMPLES.keys() | GROUPS.keys()))
    parser.add_argument("--anchor", type=datetime.fromisoformat)
    args = parser.parse_args()
    url = normalize_database_url(os.environ["TEST_DATABASE_URL"])
    db = make_url(url).database or ""
    if not db.endswith("_test") or not url.startswith("postgresql+psycopg://"):
        raise ValueError("Dedicated test database required")
    settings = Settings(database_url=SecretStr(url))
    engine = create_async_db_engine(settings)
    try:
        async with create_session_factory(engine).begin() as session:
            ref = await seed_m3(
                session,
                AddressCipher.from_settings(settings),
                args.scenario,
                database=db,
                anchor=args.anchor,
            )
        print(VERSION, args.scenario, ref.isoformat())
    finally:
        await engine.dispose()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    try:
        asyncio.run(main())
    except Exception:
        sys.exit(
            "M3 seed failed. Check TEST_DATABASE_URL, migration, M1 baseline, scenario and anchor."
        )
