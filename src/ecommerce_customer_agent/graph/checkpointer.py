"""Lease-fenced AsyncPostgresSaver for LangGraph (SPEC §5.2, §6.2, §10.1).

Every write (`aput`, `aput_writes`, `adelete_thread`, including subgraph writes)
executes inside an explicit PostgreSQL transaction on the SAME connection that
persists the checkpoint rows:
  1. `SELECT lease_token, (lease_expires_at > clock_timestamp()) FROM thread_execution_leases
      WHERE thread_id = %s FOR UPDATE`
  2. Verify token matches and lease has not expired per PG `clock_timestamp()`
  3. Persist masked checkpoint / blobs / writes and commit atomically
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager, nullcontext
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    get_serializable_checkpoint_metadata,
)
from langgraph.checkpoint.postgres import _ainternal
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.base import SerializerProtocol
from langgraph.checkpoint.serde.types import _DeltaSnapshot
from psycopg import AsyncCursor, AsyncPipeline
from psycopg.rows import DictRow, dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from ecommerce_customer_agent.observability.masking import mask_text, mask_value
from ecommerce_customer_agent.services.approval_lease import (
    ApprovalLease,
    ApprovalLeaseLostError,
)
from ecommerce_customer_agent.services.thread_lease import LeaseLostError, ThreadLease

THREAD_LEASE_CONFIG_KEY = "thread_lease"
APPROVAL_LEASE_CONFIG_KEY = "approval_lease"
_NON_CHECKPOINT_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        THREAD_LEASE_CONFIG_KEY,
        APPROVAL_LEASE_CONFIG_KEY,
        "principal",
        "llm_client",
        "order_service",
        "catalog_service",
        "context_snapshot_service",
        "knowledge_retriever",
        "address_intake",
        "address_prep_service",
        "address_exec_service",
        "after_sales_submission_service",
        "revalidate_executor",
        "trace_id",
        "review_scope",
    }
)

_FENCE_LOCK_SQL = """
    SELECT lease_token, (lease_expires_at > clock_timestamp()) AS is_valid
    FROM thread_execution_leases
    WHERE thread_id = %s
    FOR UPDATE
"""

_APPROVAL_FENCE_LOCK_SQL = """
    SELECT thread_id, resume_status, lease_token, (lease_expires_at > clock_timestamp()) AS is_valid
    FROM approval_requests
    WHERE approval_id = %s
    FOR UPDATE
"""

_RECOVERY_OPERATION_TYPES: frozenset[str] = frozenset({"approval_resume", "reconcile"})


def mask_checkpoint_payload(value: Any, *, _depth: int = 0) -> Any:
    """Recursively mask PII/secrets inside LangGraph messages and state values."""
    if _depth > 12:
        return value
    if isinstance(value, BaseMessage):
        content = value.content
        if isinstance(content, str):
            masked_content: Any = mask_text(content)
        else:
            masked_content = mask_checkpoint_payload(content, _depth=_depth + 1)
        masked_additional = mask_value(value.additional_kwargs)
        masked_meta = mask_value(value.response_metadata)
        return value.model_copy(
            update={
                "content": masked_content,
                "additional_kwargs": masked_additional,
                "response_metadata": masked_meta,
            }
        )
    if isinstance(value, str):
        return mask_text(value)
    if isinstance(value, list):
        return [mask_checkpoint_payload(item, _depth=_depth + 1) for item in value]
    if isinstance(value, tuple):
        return tuple(mask_checkpoint_payload(item, _depth=_depth + 1) for item in value)
    if isinstance(value, Mapping):
        return {
            k: mask_checkpoint_payload(v, _depth=_depth + 1)
            if not isinstance(k, str)
            else (
                mask_value(v, key_hint=k)
                if not isinstance(v, BaseMessage | list | tuple | Mapping)
                else mask_checkpoint_payload(v, _depth=_depth + 1)
            )
            for k, v in value.items()
        }
    return value


class FencedAsyncPostgresSaver(AsyncPostgresSaver):
    """AsyncPostgresSaver that fences every write with a same-tx thread lease lock."""

    def __init__(
        self,
        conn: _ainternal.Conn,
        *,
        lease: ThreadLease | None = None,
        approval_lease: ApprovalLease | None = None,
        pipe: AsyncPipeline | None = None,
        serde: SerializerProtocol | None = None,
    ) -> None:
        if pipe is not None:
            raise ValueError(
                "FencedAsyncPostgresSaver requires explicit transactions "
                "and does not allow pipeline mode."
            )
        super().__init__(conn=conn, pipe=None, serde=serde)
        self._default_lease = lease
        self._default_approval_lease = approval_lease

    def _resolve_leases(
        self,
        config: RunnableConfig | None,
        thread_id: str,
    ) -> tuple[ThreadLease, ApprovalLease | None]:
        configurable = config.get("configurable", {}) if config is not None else {}
        candidate: Any = configurable.get(THREAD_LEASE_CONFIG_KEY)
        if candidate is None:
            candidate = self._default_lease

        if not isinstance(candidate, ThreadLease):
            raise LeaseLostError(thread_id, "missing_thread_lease")
        if candidate.thread_id != thread_id:
            raise LeaseLostError(thread_id, "lease_thread_mismatch")

        approval_candidate: Any = configurable.get(APPROVAL_LEASE_CONFIG_KEY)
        if approval_candidate is None:
            approval_candidate = self._default_approval_lease

        if candidate.operation_type in _RECOVERY_OPERATION_TYPES:
            if not isinstance(approval_candidate, ApprovalLease):
                raise ApprovalLeaseLostError(
                    "<missing>",
                    thread_id,
                    "missing_approval_lease_for_recovery",
                )
            if approval_candidate.thread_id != thread_id:
                raise ApprovalLeaseLostError(
                    approval_candidate.approval_id,
                    thread_id,
                    "approval_lease_thread_mismatch",
                )
            expected_status = (
                "resuming" if candidate.operation_type == "approval_resume" else "reconciling"
            )
            if approval_candidate.expected_resume_status != expected_status:
                raise ApprovalLeaseLostError(
                    approval_candidate.approval_id,
                    thread_id,
                    f"approval_lease_mode_mismatch:{approval_candidate.expected_resume_status}",
                )
            return candidate, approval_candidate

        if approval_candidate is not None:
            if not isinstance(approval_candidate, ApprovalLease):
                raise ApprovalLeaseLostError(
                    "<invalid>",
                    thread_id,
                    "invalid_approval_lease_object",
                )
            if approval_candidate.thread_id != thread_id:
                raise ApprovalLeaseLostError(
                    approval_candidate.approval_id,
                    thread_id,
                    "approval_lease_thread_mismatch",
                )
            return candidate, approval_candidate

        return candidate, None

    @asynccontextmanager
    async def _fenced_write_cursor(
        self,
        lease: ThreadLease,
        approval_lease: ApprovalLease | None = None,
    ) -> AsyncGenerator[AsyncCursor[DictRow], None]:
        """Acquire a connection, start an explicit PG tx, and lock+verify leases."""
        lock = nullcontext() if isinstance(self.conn, AsyncConnectionPool) else self.lock
        async with (
            lock,
            _ainternal.get_connection(self.conn) as conn,
            conn.transaction(),
            conn.cursor(binary=True, row_factory=dict_row) as cur,
        ):
            # Strict write-time lock order (SPEC §6.2): thread_execution_leases FIRST
            await cur.execute(_FENCE_LOCK_SQL, (lease.thread_id,))
            row = await cur.fetchone()
            if row is None:
                raise LeaseLostError(lease.thread_id, "lease_row_missing")
            if row["lease_token"] != lease.lease_token:
                raise LeaseLostError(lease.thread_id, "lease_token_mismatch")
            if not bool(row["is_valid"]):
                raise LeaseLostError(lease.thread_id, "lease_expired")

            # approval_requests SECOND (required for recovery/reconcile writes)
            if approval_lease is not None:
                await cur.execute(_APPROVAL_FENCE_LOCK_SQL, (approval_lease.approval_id,))
                arow = await cur.fetchone()
                if arow is None:
                    raise ApprovalLeaseLostError(
                        approval_lease.approval_id,
                        lease.thread_id,
                        "approval_row_missing",
                    )
                if arow["thread_id"] != lease.thread_id:
                    raise ApprovalLeaseLostError(
                        approval_lease.approval_id,
                        lease.thread_id,
                        "approval_thread_mismatch",
                    )
                if arow["resume_status"] != approval_lease.expected_resume_status:
                    raise ApprovalLeaseLostError(
                        approval_lease.approval_id,
                        lease.thread_id,
                        f"approval_resume_status_mismatch:{arow['resume_status']}",
                    )
                if arow["lease_token"] != approval_lease.lease_token:
                    raise ApprovalLeaseLostError(
                        approval_lease.approval_id,
                        lease.thread_id,
                        "approval_lease_token_mismatch",
                    )
                if not bool(arow["is_valid"]):
                    raise ApprovalLeaseLostError(
                        approval_lease.approval_id,
                        lease.thread_id,
                        "approval_lease_expired",
                    )

            yield cur

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Persist a masked checkpoint and blobs inside a lease-fenced transaction."""
        configurable = config["configurable"].copy()
        thread_id = str(configurable.pop("thread_id"))
        checkpoint_ns = str(configurable.pop("checkpoint_ns", ""))
        checkpoint_id = configurable.pop("checkpoint_id", None)

        lease, approval_lease = self._resolve_leases(config, thread_id)

        copy: dict[str, Any] = dict(checkpoint)
        masked_channel_values = {
            k: mask_checkpoint_payload(v) for k, v in checkpoint["channel_values"].items()
        }
        copy["channel_values"] = masked_channel_values.copy()
        next_config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

        blob_values: dict[str, Any] = {}
        for k, v in masked_channel_values.items():
            if isinstance(v, _DeltaSnapshot):
                blob_values[k] = copy["channel_values"].pop(k)
                copy["channel_values"][k] = True
            elif v is None or isinstance(v, str | int | float | bool):
                pass
            else:
                blob_values[k] = copy["channel_values"].pop(k)

        sanitized_config: RunnableConfig = {
            "configurable": {
                k: v
                for k, v in config.get("configurable", {}).items()
                if k not in _NON_CHECKPOINT_CONFIG_KEYS
            }
        }
        serializable_meta = mask_value(
            get_serializable_checkpoint_metadata(sanitized_config, metadata)
        )

        blob_rows = None
        if blob_versions := {k: v for k, v in new_versions.items() if k in blob_values}:
            blob_rows = await asyncio.to_thread(
                self._dump_blobs,
                thread_id,
                checkpoint_ns,
                blob_values,
                blob_versions,
            )

        async with self._fenced_write_cursor(lease, approval_lease) as cur:
            if blob_rows:
                await cur.executemany(self.UPSERT_CHECKPOINT_BLOBS_SQL, blob_rows)
            await cur.execute(
                self.UPSERT_CHECKPOINTS_SQL,
                (
                    thread_id,
                    checkpoint_ns,
                    checkpoint["id"],
                    checkpoint_id,
                    Jsonb(copy),
                    Jsonb(serializable_meta),
                ),
            )

        return next_config

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Persist masked pending writes inside a lease-fenced transaction."""
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(config["configurable"]["checkpoint_id"])
        lease, approval_lease = self._resolve_leases(config, thread_id)

        masked_writes = [(channel, mask_checkpoint_payload(val)) for channel, val in writes]
        query = (
            self.UPSERT_CHECKPOINT_WRITES_SQL
            if all(w[0] in WRITES_IDX_MAP for w in masked_writes)
            else self.INSERT_CHECKPOINT_WRITES_SQL
        )
        params = await asyncio.to_thread(
            self._dump_writes,
            thread_id,
            checkpoint_ns,
            checkpoint_id,
            task_id,
            task_path,
            masked_writes,
        )
        async with self._fenced_write_cursor(lease, approval_lease) as cur:
            await cur.executemany(query, params)

    async def adelete_thread(self, thread_id: str) -> None:
        """Delete checkpoints for ``thread_id`` only while holding a valid thread lease."""
        lease, approval_lease = self._resolve_leases(None, str(thread_id))
        async with self._fenced_write_cursor(lease, approval_lease) as cur:
            await cur.execute("DELETE FROM checkpoints WHERE thread_id = %s", (str(thread_id),))
            await cur.execute(
                "DELETE FROM checkpoint_blobs WHERE thread_id = %s",
                (str(thread_id),),
            )
            await cur.execute(
                "DELETE FROM checkpoint_writes WHERE thread_id = %s",
                (str(thread_id),),
            )
