"""CLI entrypoint for idempotent M2 PR-07 isolated shipment sample loading."""

from __future__ import annotations

import asyncio
import sys

from ecommerce_customer_agent.db.m2_shipment_seed import run_m2_shipment_seed


def main() -> None:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    counts = asyncio.run(run_m2_shipment_seed())
    print(
        f"Seeded M2 shipment samples: orders={counts['orders']}, shipments={counts['shipments']}."
    )


if __name__ == "__main__":
    main()
