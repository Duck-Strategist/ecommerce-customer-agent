"""Explicit demo/operator CLI to settle ``processing`` after-sales tickets (SPEC §5.2).

Never bound to any LLM or customer-facing chat tool.
Usage:
    uv run python -m ecommerce_customer_agent.services.after_sales_settlement \
        --ticket-id tkt_xxx --status completed --reason "simulated_settlement_ok"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Literal

from ecommerce_customer_agent.config import Settings
from ecommerce_customer_agent.db.session import create_async_db_engine, create_session_factory
from ecommerce_customer_agent.services.after_sales import AfterSalesSettlementService


async def _run_cli(
    *,
    ticket_id: str,
    status: Literal["completed", "failed"],
    reason: str,
) -> int:
    settings = Settings()
    engine = create_async_db_engine(settings)
    try:
        service = AfterSalesSettlementService(create_session_factory(engine))
        res = await service.settle_processing_ticket(
            ticket_id=ticket_id,
            target_status=status,
            outcome_reason=reason,
        )
        print(json.dumps(res.model_dump(), ensure_ascii=False))
        return 0 if res.ok else 1
    finally:
        await engine.dispose()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Settle a simulated processing after-sales ticket (demo/test only)."
    )
    parser.add_argument("--ticket-id", required=True, help="Target after_sales_tickets.ticket_id")
    parser.add_argument(
        "--status",
        required=True,
        choices=("completed", "failed"),
        help="Target simulated terminal status",
    )
    parser.add_argument(
        "--reason",
        default="simulated_processing_settled",
        help="Sanitized outcome reason",
    )
    args = parser.parse_args(argv)
    return asyncio.run(
        _run_cli(
            ticket_id=args.ticket_id,
            status=args.status,
            reason=args.reason,
        )
    )


if __name__ == "__main__":
    sys.exit(main())
