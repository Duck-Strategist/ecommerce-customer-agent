"""CLI entrypoint for idempotent M1 seed data loading."""

from __future__ import annotations

import asyncio
import sys

from ecommerce_customer_agent.db.seed import run_seed


def main() -> None:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    counts = asyncio.run(run_seed())
    print(f"Seeded M1 data: users={counts['users']}, orders={counts['orders']}.")


if __name__ == "__main__":
    main()
