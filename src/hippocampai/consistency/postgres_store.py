"""PostgreSQL-backed durable mutation and lifecycle state stores.

Used by distributed API/SDK deployments where SQLite metadata cannot be shared
safely across workers. The schema is managed by the supported
``hippocampai-metadata migrate`` runner (migrations 0002/0003/0004).
"""

from __future__ import annotations

import hashlib
import json
import logging
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterator, Optional
from uuid import uuid4

from hippocampai.consistency.errors import (
    IdempotencyConflictError,
    OperationLeaseError,
    StaleOperationError,
    VersionConflictError,
)
from hippocampai.consistency.lifecycle_store import LifecycleStateStore
from hippocampai.consistency.store import (
    EntityVersion,
    MutationRecord,
    MutationStore,
    TombstoneRecord,
    _json,
    _parse_dt,
    _row_value,
    _utcnow,
    request_hash,
)

logger = logging.getLogger(__name__)


def _pg_connection_kwargs(config: Any) -> dict[str, Any]:
    return {
        "host": str(getattr(config, "postgres_host", "localhost")),
        "port": int(getattr(config, "postgres_port", 5432)),
        "dbname": str(getattr(config, "postgres_db", "hippocampai")),
        "user": str(getattr(config, "postgres_user", "hippocampai")),
        "password": str(getattr(config, "postgres_password", "")),
        "connect_timeout": 10,
    }


class _PostgresPoolMixin:
    """Lazily creates a psycopg2 connection pool and typed cursor helpers."""

    def _init_pool(self, config: Any) -> None:
        try:
            from psycopg2.extras import RealDictCursor
            from psycopg2.pool import ThreadedConnectionPool
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "psycopg2 is required for PostgreSQL mutation/lifecycle stores; "
                "install with pip install 'hippocampai[postgres]'"
            ) from exc
        self._psycopg2 = __import__("psycopg2")
        self._RealDictCursor = RealDictCursor
        kwargs = _pg_connection_kwargs(config)
        self._pool = ThreadedConnectionPool(1, 8, **kwargs)
        self._connection_kwargs = kwargs

    @contextmanager
    def _pg_cursor(self, *, write: bool = False) -> Iterator[Any]:
        conn = self._pool.getconn()
        try:
            conn.autocommit = False
            with conn.cursor(cursor_factory=self._RealDictCursor) as cur:
                yield cur
            if write:
                conn.commit()
            else:
                conn.rollback()
        except Exception:
            conn.rollback()
            raise
        finally:
            self._pool.putconn(conn)

    def close(self) -> None:
        pool = getattr(self, "_pool", None)
        if pool is not None:
            pool.closeall()
            self._pool = None


class PostgresMutationStore(_PostgresPoolMixin, MutationStore):
    """Same outbox/tombstone/version/lease contract as MutationStore, backed by PostgreSQL."""

    batch_mutations_supported = True

    def __init__(self, config: Any) -> None:
        self.config = config
        self.db_path = f"postgresql://{getattr(config, 'postgres_host', 'localhost')}:{getattr(config, 'postgres_port', 5432)}/{getattr(config, 'postgres_db', 'hippocampai')}"
        self._init_pool(config)
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        required = {
            "memory_mutations": {
                "expected_version",
                "reserved_version",
                "lease_owner",
                "lease_expires_at",
                "fencing_token",
                "batch_id",
            },
            "memory_tombstones": set(),
            "memory_entity_versions": {"committed_result"},
            "memory_batches": set(),
            "memory_tenant_versions": set(),
            "memory_change_log": set(),
        }
        with self._pg_cursor(write=False) as cur:
            for table, columns in required.items():
                cur.execute("SELECT to_regclass(%s) AS table_name", (f"public.{table}",))
                row = cur.fetchone()
                if not row or row["table_name"] is None:
                    raise RuntimeError(
                        f"PostgreSQL metadata table {table!r} is missing; run "
                        "'hippocampai-metadata migrate' first"
                    )
                if columns:
                    cur.execute(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = 'public' AND table_name = %s",
                        (table,),
                    )
                    present = {str(item["column_name"]) for item in cur.fetchall()}
                    missing = sorted(columns - present)
                    if missing:
                        raise RuntimeError(
                            f"PostgreSQL metadata table {table!r} is missing columns "
                            f"{missing}; run 'hippocampai-metadata migrate' first"
                        )

    @staticmethod
    def _operation_from_row(row: Any) -> MutationRecord:
        return MutationRecord(
            operation_id=row["operation_id"],
            idempotency_key=row["idempotency_key"],
            user_id=row["user_id"],
            memory_id=row["memory_id"],
            operation=row["operation"],
            request_hash=row["request_hash"],
            status=row["status"],
            payload=_json(row.get("payload"), {}),
            result=_json(row.get("result"), None),
            attempts=int(row["attempts"] or 0),
            last_error=row["last_error"],
            created_at=_parse_dt(row["created_at"]),
            updated_at=_parse_dt(row["updated_at"]),
            completed_at=_parse_dt(row["completed_at"]),
            expected_version=(
                int(row["expected_version"]) if row.get("expected_version") is not None else None
            ),
            reserved_version=(
                int(row["reserved_version"]) if row.get("reserved_version") is not None else None
            ),
            lease_owner=row.get("lease_owner"),
            lease_expires_at=_parse_dt(row.get("lease_expires_at")),
            fencing_token=int(row.get("fencing_token") or 0),
            batch_id=row.get("batch_id"),
        )

    @staticmethod
    def _tombstone_from_row(row: Any) -> TombstoneRecord:
        return TombstoneRecord(
            memory_id=row["memory_id"],
            user_id=row["user_id"],
            reason=row["reason"],
            operation_id=row["operation_id"],
            metadata=_json(row.get("metadata"), {}),
            deleted_at=_parse_dt(row["deleted_at"]) or _utcnow(),
        )

    @staticmethod
    def _version_from_row(row: Any) -> EntityVersion:
        return EntityVersion(
            memory_id=row["memory_id"],
            user_id=row["user_id"],
            version=int(row["version"]),
            deleted=bool(row["deleted"]),
            updated_at=_parse_dt(row["updated_at"]) or _utcnow(),
            committed_result=_json(_row_value(row, "committed_result"), None),
        )

    @staticmethod
    def _memory_lock_key(memory_id: str) -> int:
        digest = hashlib.sha256(str(memory_id).encode()).hexdigest()[:16]
        return int(digest, 16) % (2**63 - 1)

    @classmethod
    def _lock_memory(cls, cur: Any, memory_id: str) -> None:
        """Serialize all mutations for one memory before locking version/mutation rows."""
        cur.execute("SELECT pg_advisory_xact_lock(%s)", (cls._memory_lock_key(memory_id),))

    def _lock_operation_memory(self, cur: Any, operation_id: str) -> bool:
        cur.execute(
            "SELECT memory_id FROM memory_mutations WHERE operation_id = %s", (operation_id,)
        )
        row = cur.fetchone()
        if row is None:
            return False
        self._lock_memory(cur, row["memory_id"])
        return True

    def begin_operation(
        self,
        *,
        user_id: str,
        memory_id: str,
        operation: str,
        payload: dict[str, Any],
        idempotency_key: Optional[str] = None,
        operation_id: Optional[str] = None,
        request_digest: Optional[str] = None,
        tombstone_reason: Optional[str] = None,
        tombstone_metadata: Optional[dict[str, Any]] = None,
        expected_version: Optional[int] = None,
        claim_owner: Optional[str] = None,
        lease_seconds: Optional[float] = None,
        batch_id: Optional[str] = None,
    ) -> tuple[MutationRecord, bool]:
        if lease_seconds is None:
            lease_seconds = 60.0
        lease_seconds = max(0.001, float(lease_seconds))
        op_id = operation_id or str(uuid4())
        digest = request_digest or request_hash(payload)
        now = _utcnow()
        payload_json = json.dumps(payload, default=str)
        tombstone_json = json.dumps(tombstone_metadata or {}, default=str)
        lease_expires = now + timedelta(seconds=lease_seconds) if claim_owner else None
        with self._pg_cursor(write=True) as cur:
            if idempotency_key is not None:
                cur.execute(
                    "SELECT * FROM memory_mutations "
                    "WHERE user_id = %s AND idempotency_key = %s FOR UPDATE",
                    (user_id, idempotency_key),
                )
                existing = cur.fetchone()
                if existing is not None:
                    if existing["request_hash"] != digest:
                        raise IdempotencyConflictError(
                            "Idempotency key was reused with a different request payload"
                        )
                    return self._operation_from_row(existing), False

            self._lock_memory(cur, memory_id)
            cur.execute(
                "SELECT version FROM memory_entity_versions WHERE memory_id = %s FOR UPDATE",
                (memory_id,),
            )
            version_row = cur.fetchone()
            current_version = int(version_row["version"]) if version_row is not None else 0
            if expected_version is not None and expected_version != current_version:
                raise VersionConflictError(memory_id, expected_version, current_version)

            cur.execute(
                "SELECT * FROM memory_mutations WHERE memory_id = %s AND status = 'pending' "
                "FOR UPDATE",
                (memory_id,),
            )
            for pending in cur.fetchall():
                lease_owner = pending.get("lease_owner")
                lease_exp = _parse_dt(pending.get("lease_expires_at"))
                leased = bool(
                    lease_owner
                    and lease_exp is not None
                    and lease_exp.astimezone(timezone.utc) > now
                )
                if leased:
                    reserved = pending.get("reserved_version")
                    actual = int(reserved) if reserved is not None else current_version + 1
                    raise VersionConflictError(
                        memory_id,
                        expected_version if expected_version is not None else current_version,
                        actual,
                    )
                cur.execute(
                    "UPDATE memory_mutations SET status = 'stale', last_error = %s, "
                    "updated_at = %s, completed_at = %s, lease_owner = NULL, "
                    "lease_expires_at = NULL WHERE operation_id = %s AND status = 'pending'",
                    (
                        "superseded_by_newer_reservation",
                        now,
                        now,
                        pending["operation_id"],
                    ),
                )

            reserved_version = current_version + 1
            fencing_token = 1 if claim_owner else 0
            cur.execute(
                """
                INSERT INTO memory_mutations (
                    operation_id, idempotency_key, user_id, memory_id, operation,
                    request_hash, status, payload, created_at, updated_at,
                    expected_version, reserved_version, lease_owner,
                    lease_expires_at, fencing_token, batch_id
                ) VALUES (%s, %s, %s, %s, %s, %s, 'pending', %s::jsonb, %s, %s,
                          %s, %s, %s, %s, %s, %s)
                """,
                (
                    op_id,
                    idempotency_key,
                    user_id,
                    memory_id,
                    operation,
                    digest,
                    payload_json,
                    now,
                    now,
                    expected_version if expected_version is not None else current_version,
                    reserved_version,
                    claim_owner,
                    lease_expires,
                    fencing_token,
                    batch_id,
                ),
            )
            if tombstone_reason is not None:
                cur.execute(
                    """
                    INSERT INTO memory_tombstones (
                        memory_id, user_id, reason, operation_id, metadata, deleted_at
                    ) VALUES (%s, %s, %s, %s, %s::jsonb, %s)
                    ON CONFLICT(memory_id) DO NOTHING
                    """,
                    (
                        memory_id,
                        user_id,
                        tombstone_reason,
                        op_id,
                        tombstone_json,
                        now,
                    ),
                )
            cur.execute("SELECT * FROM memory_mutations WHERE operation_id = %s", (op_id,))
            return self._operation_from_row(cur.fetchone()), True

    def begin_create_operations_batch(
        self, requests: list[dict[str, Any]]
    ) -> list[MutationRecord]:
        """Reserve many create operations in one PostgreSQL transaction.

        Advisory locks are acquired in deterministic memory-ID order to avoid
        deadlocks between concurrent batches. Every validation/mutation runs in
        one transaction, so any conflict/lease/error rolls the entire batch
        back (matching the SQLite batch contract).
        """
        if not requests:
            return []
        now = _utcnow()
        records: list[MutationRecord] = []
        with self._pg_cursor(write=True) as cur:
            memory_ids = sorted(
                {str(request["memory_id"]) for request in requests}
            )
            for memory_id in memory_ids:
                self._lock_memory(cur, memory_id)
            for request in requests:
                user_id = str(request["user_id"])
                memory_id = str(request["memory_id"])
                payload = request["payload"]
                digest = str(request.get("request_digest") or request_hash(payload))
                claim_owner = request.get("claim_owner")
                lease_seconds = max(0.001, float(request.get("lease_seconds", 60.0)))
                lease_expires = (
                    now + timedelta(seconds=lease_seconds) if claim_owner else None
                )
                cur.execute(
                    "SELECT operation_id, reserved_version, lease_owner, lease_expires_at "
                    "FROM memory_mutations WHERE memory_id = %s AND status = 'pending' "
                    "FOR UPDATE",
                    (memory_id,),
                )
                for pending in cur.fetchall():
                    lease_exp = _parse_dt(pending.get("lease_expires_at"))
                    leased = bool(
                        pending.get("lease_owner")
                        and lease_exp is not None
                        and lease_exp.astimezone(timezone.utc) > now
                    )
                    if leased:
                        reserved = pending.get("reserved_version")
                        raise VersionConflictError(
                            memory_id,
                            0,
                            int(reserved) if reserved is not None else 1,
                        )
                    cur.execute(
                        "UPDATE memory_mutations SET status = 'stale', last_error = %s, "
                        "updated_at = %s, completed_at = %s, lease_owner = NULL, "
                        "lease_expires_at = NULL WHERE operation_id = %s AND status = 'pending'",
                        (
                            "superseded_by_newer_reservation",
                            now,
                            now,
                            pending["operation_id"],
                        ),
                    )
                cur.execute(
                    "SELECT version FROM memory_entity_versions WHERE memory_id = %s FOR UPDATE",
                    (memory_id,),
                )
                version_row = cur.fetchone()
                current_version = int(version_row["version"]) if version_row else 0
                reserved_version = current_version + 1
                op_id = str(uuid4())
                fencing_token = 1 if claim_owner else 0
                payload_json = json.dumps(payload, default=str)
                cur.execute(
                    """
                    INSERT INTO memory_mutations (
                        operation_id, idempotency_key, user_id, memory_id, operation,
                        request_hash, status, payload, created_at, updated_at,
                        expected_version, reserved_version, lease_owner,
                        lease_expires_at, fencing_token, batch_id
                    ) VALUES (%s, NULL, %s, %s, 'create', %s, 'pending', %s::jsonb, %s, %s,
                              %s, %s, %s, %s, %s, %s)
                    RETURNING *
                    """,
                    (
                        op_id,
                        user_id,
                        memory_id,
                        digest,
                        payload_json,
                        now,
                        now,
                        current_version,
                        reserved_version,
                        claim_owner,
                        lease_expires,
                        fencing_token,
                        request.get("batch_id"),
                    ),
                )
                records.append(self._operation_from_row(cur.fetchone()))
        return records

    def complete_operations_batch(
        self, completions: list[dict[str, Any]]
    ) -> list[MutationRecord]:
        """Complete many leased operations atomically in PostgreSQL.

        Validation (pending/completed status, fencing token, owner, lease
        expiry, reserved-version continuity) runs for all completions before
        any writes. Any mismatch raises and rolls back the entire transaction,
        so callers retain exact per-item fallback/error semantics.
        """
        if not completions:
            return []
        now = _utcnow()
        with self._pg_cursor(write=True) as cur:
            operation_ids = [str(c["operation_id"]) for c in completions]
            cur.execute(
                "SELECT memory_id FROM memory_mutations WHERE operation_id = ANY(%s)",
                (operation_ids,),
            )
            memory_ids = sorted({str(row["memory_id"]) for row in cur.fetchall()})
            for memory_id in memory_ids:
                self._lock_memory(cur, memory_id)

            cur.execute(
                "SELECT * FROM memory_mutations WHERE operation_id = ANY(%s) FOR UPDATE",
                (operation_ids,),
            )
            rows_by_id = {
                str(row["operation_id"]): self._operation_from_row(row)
                for row in cur.fetchall()
            }
            results: list[Optional[MutationRecord]] = [None] * len(completions)
            validated: list[tuple[int, dict[str, Any], MutationRecord, Optional[str]]] = []
            version_rows: dict[str, int] = {}
            for index, completion in enumerate(completions):
                operation_id = str(completion["operation_id"])
                record = rows_by_id.get(operation_id)
                if record is None:
                    raise StaleOperationError(operation_id, "operation_not_found")
                result = completion.get("result")
                result_json = (
                    json.dumps(result, default=str) if result is not None else None
                )
                mark_version = completion.get("mark_version")
                fencing_token = completion.get("fencing_token")
                owner = completion.get("owner")
                if record.status == "completed":
                    results[index] = record
                    continue
                if record.status != "pending":
                    raise StaleOperationError(
                        operation_id, f"operation_status_{record.status}"
                    )
                if fencing_token is not None and record.fencing_token != int(fencing_token):
                    raise StaleOperationError(operation_id, "fencing_token_mismatch")
                if (
                    record.lease_expires_at is not None
                    and record.lease_expires_at.astimezone(timezone.utc) <= now
                ):
                    raise StaleOperationError(operation_id, "lease_expired")
                if (
                    owner is not None
                    and record.lease_owner is not None
                    and record.lease_owner != owner
                ):
                    raise OperationLeaseError(operation_id, record.lease_owner)
                if (
                    mark_version is not None
                    and record.reserved_version is not None
                    and record.memory_id not in version_rows
                ):
                    cur.execute(
                        "SELECT version FROM memory_entity_versions "
                        "WHERE memory_id = %s FOR UPDATE",
                        (record.memory_id,),
                    )
                    version_row = cur.fetchone()
                    version_rows[record.memory_id] = (
                        int(version_row["version"]) if version_row else 0
                    )
                if (
                    mark_version is not None
                    and record.reserved_version is not None
                ):
                    current_version = version_rows[record.memory_id]
                    if current_version >= int(record.reserved_version):
                        raise StaleOperationError(operation_id, "newer_version_committed")
                    if current_version != int(record.reserved_version) - 1:
                        raise StaleOperationError(operation_id, "reserved_version_gap")
                validated.append((index, completion, record, result_json))

            for index, completion, record, result_json in validated:
                mark_version = completion.get("mark_version")
                result_value = json.loads(result_json) if result_json else None
                tenant_version: Optional[int] = None
                change_seq: Optional[int] = None
                if mark_version is not None:
                    if record.reserved_version is not None:
                        self._set_version_unlocked(
                            cur,
                            now_iso=now,
                            memory_id=record.memory_id,
                            user_id=str(mark_version.get("user_id", record.user_id)),
                            version=int(record.reserved_version),
                            deleted=bool(mark_version.get("deleted", False)),
                            committed_result=result_json,
                        )
                        version_rows[record.memory_id] = int(record.reserved_version)
                    else:
                        self._apply_version_unlocked(
                            cur,
                            now_iso=now,
                            memory_id=str(
                                mark_version.get("memory_id", record.memory_id)
                            ),
                            user_id=str(mark_version.get("user_id", record.user_id)),
                            deleted=bool(mark_version.get("deleted", False)),
                            create=bool(mark_version.get("create", False)),
                            committed_result=result_json,
                        )
                    tenant_version, change_seq = self._record_tenant_change(
                        cur,
                        now=now,
                        user_id=str(mark_version.get("user_id", record.user_id)),
                        memory_id=str(
                            mark_version.get("memory_id", record.memory_id)
                        ),
                        collection=mark_version.get("collection"),
                        operation=str(record.operation),
                        deleted=bool(mark_version.get("deleted", False)),
                    )
                cur.execute(
                    """
                    UPDATE memory_mutations
                    SET status = 'completed', result = %s::jsonb, last_error = NULL,
                        completed_at = %s, updated_at = %s,
                        lease_owner = NULL, lease_expires_at = NULL
                    WHERE operation_id = %s AND status = 'pending'
                    RETURNING *
                    """,
                    (result_json, now, now, record.operation_id),
                )
                updated_row = cur.fetchone()
                if updated_row is None:
                    raise StaleOperationError(record.operation_id, "concurrent_completion")
                updated = self._operation_from_row(updated_row)
                updated.result = result_value
                updated.tenant_version = tenant_version
                updated.change_seq = change_seq
                results[index] = updated
        return [record for record in results if record is not None]

    def claim_operation(
        self,
        operation_id: str,
        owner: str,
        lease_seconds: float = 60.0,
    ) -> Optional[MutationRecord]:
        now = _utcnow()
        lease_seconds = max(0.001, float(lease_seconds))
        new_expiry = now + timedelta(seconds=lease_seconds)
        stale_reason: Optional[str] = None
        with self._pg_cursor(write=True) as cur:
            if not self._lock_operation_memory(cur, operation_id):
                return None
            cur.execute(
                "SELECT * FROM memory_mutations WHERE operation_id = %s FOR UPDATE",
                (operation_id,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            record = self._operation_from_row(row)
            if record.status != "pending":
                stale_reason = f"operation_status_{record.status}"
            if stale_reason is None and record.reserved_version is not None:
                cur.execute(
                    "SELECT version FROM memory_entity_versions WHERE memory_id = %s FOR UPDATE",
                    (record.memory_id,),
                )
                version_row = cur.fetchone()
                current_version = int(version_row["version"]) if version_row else 0
                if current_version >= record.reserved_version:
                    cur.execute(
                        "UPDATE memory_mutations SET status = 'stale', last_error = %s, "
                        "updated_at = %s, completed_at = %s, lease_owner = NULL, "
                        "lease_expires_at = NULL WHERE operation_id = %s AND status = 'pending'",
                        ("newer_version_committed", now, now, operation_id),
                    )
                    stale_reason = "newer_version_committed"
            if stale_reason is not None:
                # Commit the stale transition inside the transaction and raise after exit.
                pass
            else:
                if (
                    record.lease_owner is not None
                    and record.lease_owner != owner
                    and record.lease_expires_at is not None
                    and record.lease_expires_at.astimezone(timezone.utc) > now
                ):
                    raise OperationLeaseError(operation_id, record.lease_owner)
                new_token = record.fencing_token + 1
                cur.execute(
                    "UPDATE memory_mutations SET lease_owner = %s, lease_expires_at = %s, "
                    "fencing_token = %s, updated_at = %s WHERE operation_id = %s "
                    "AND status = 'pending' RETURNING *",
                    (owner, new_expiry, new_token, now, operation_id),
                )
                return self._operation_from_row(cur.fetchone())
        if stale_reason is not None:
            raise StaleOperationError(operation_id, stale_reason)
        return None

    def renew_lease(
        self,
        operation_id: str,
        owner: str,
        fencing_token: int,
        lease_seconds: float = 60.0,
    ) -> Optional[MutationRecord]:
        now = _utcnow()
        new_expiry = now + timedelta(seconds=max(0.001, float(lease_seconds)))
        stale_reason: Optional[str] = None
        result: Optional[MutationRecord] = None
        with self._pg_cursor(write=True) as cur:
            if not self._lock_operation_memory(cur, operation_id):
                return None
            cur.execute(
                "SELECT * FROM memory_mutations WHERE operation_id = %s FOR UPDATE",
                (operation_id,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            record = self._operation_from_row(row)
            if (
                record.status != "pending"
                or record.lease_owner != owner
                or record.fencing_token != int(fencing_token)
            ):
                stale_reason = "lease_owner_or_fencing_token_mismatch"
            else:
                cur.execute(
                    "UPDATE memory_mutations SET lease_expires_at = %s, updated_at = %s "
                    "WHERE operation_id = %s RETURNING *",
                    (new_expiry, now, operation_id),
                )
                result = self._operation_from_row(cur.fetchone())
        if stale_reason is not None:
            raise StaleOperationError(operation_id, stale_reason)
        return result

    def retry_operation(self, operation_id: str) -> Optional[MutationRecord]:
        now = _utcnow()
        with self._pg_cursor(write=True) as cur:
            if not self._lock_operation_memory(cur, operation_id):
                return None
            cur.execute(
                """
                UPDATE memory_mutations
                SET status = 'pending', updated_at = %s, completed_at = NULL,
                    lease_owner = NULL, lease_expires_at = NULL
                WHERE operation_id = %s AND status IN ('pending', 'failed')
                RETURNING *
                """,
                (now, operation_id),
            )
            row = cur.fetchone()
            return self._operation_from_row(row) if row else None

    @staticmethod
    def _record_tenant_change(
        cur: Any,
        *,
        now: datetime,
        user_id: str,
        memory_id: str,
        collection: Optional[str],
        operation: str,
        deleted: bool,
    ) -> tuple[int, int]:
        cur.execute(
            """
            INSERT INTO memory_tenant_versions (user_id, version, updated_at)
            VALUES (%s, 1, %s)
            ON CONFLICT(user_id) DO UPDATE SET
                version = memory_tenant_versions.version + 1,
                updated_at = EXCLUDED.updated_at
            RETURNING version
            """,
            (user_id, now),
        )
        tenant_version = int(cur.fetchone()["version"])
        cur.execute(
            """
            INSERT INTO memory_change_log
                (user_id, memory_id, collection, operation, deleted, version, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            RETURNING seq
            """,
            (user_id, memory_id, collection, operation, bool(deleted), tenant_version, now),
        )
        change_seq = int(cur.fetchone()["seq"])
        return tenant_version, change_seq

    def get_change_events_since(
        self, user_id: str, after_version: int = 0, limit: int = 1000
    ) -> list[dict[str, Any]]:
        with self._pg_cursor() as cur:
            cur.execute(
                """
                SELECT seq, memory_id, collection, operation, deleted, version, created_at
                FROM memory_change_log
                WHERE user_id = %s AND version > %s
                ORDER BY version ASC, seq ASC
                LIMIT %s
                """,
                (user_id, int(after_version), max(1, min(int(limit), 5000))),
            )
            return [
                {
                    "seq": int(row["seq"]),
                    "memory_id": str(row["memory_id"]),
                    "collection": row.get("collection"),
                    "operation": row.get("operation"),
                    "deleted": bool(row.get("deleted")),
                    "version": int(row["version"]),
                    "created_at": row["created_at"],
                }
                for row in cur.fetchall()
            ]

    def get_max_change_version(self, user_id: str) -> int:
        with self._pg_cursor() as cur:
            cur.execute(
                "SELECT version FROM memory_tenant_versions WHERE user_id = %s", (user_id,)
            )
            row = cur.fetchone()
            return int(row["version"]) if row is not None else 0

    def complete_operation(
        self,
        operation_id: str,
        result: Any = None,
        *,
        mark_version: Optional[dict[str, Any]] = None,
        fencing_token: Optional[int] = None,
        owner: Optional[str] = None,
    ) -> Optional[MutationRecord]:
        now = _utcnow()
        result_json = json.dumps(result, default=str) if result is not None else None
        stale_reason: Optional[str] = None
        lease_reason: Optional[str] = None
        lease_owner_conflict: Optional[str] = None
        completed: Optional[MutationRecord] = None
        with self._pg_cursor(write=True) as cur:
            if not self._lock_operation_memory(cur, operation_id):
                return None
            cur.execute(
                "SELECT * FROM memory_mutations WHERE operation_id = %s FOR UPDATE",
                (operation_id,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            record = self._operation_from_row(row)
            if record.status == "completed":
                return record
            if record.status != "pending":
                stale_reason = f"operation_status_{record.status}"
            if stale_reason is None and fencing_token is not None:
                if record.fencing_token != int(fencing_token):
                    stale_reason = "fencing_token_mismatch"
                elif (
                    record.lease_expires_at is not None
                    and record.lease_expires_at.astimezone(timezone.utc) <= now
                ):
                    lease_reason = "lease_expired"
            if (
                stale_reason is None
                and lease_reason is None
                and owner is not None
                and record.lease_owner is not None
                and record.lease_owner != owner
            ):
                lease_owner_conflict = record.lease_owner
            current_version: Optional[int] = None
            if stale_reason is None and lease_reason is None and mark_version is not None:
                cur.execute(
                    "SELECT version FROM memory_entity_versions WHERE memory_id = %s FOR UPDATE",
                    (record.memory_id,),
                )
                version_row = cur.fetchone()
                current_version = int(version_row["version"]) if version_row else 0
                if record.reserved_version is not None and current_version >= int(
                    record.reserved_version
                ):
                    cur.execute(
                        "UPDATE memory_mutations SET status = 'stale', last_error = %s, "
                        "updated_at = %s, completed_at = %s, lease_owner = NULL, "
                        "lease_expires_at = NULL WHERE operation_id = %s AND status = 'pending'",
                        ("newer_version_committed", now, now, operation_id),
                    )
                    stale_reason = "newer_version_committed"
            if stale_reason is None and lease_reason is None and lease_owner_conflict is None:
                if mark_version is not None:
                    if (
                        record.reserved_version is not None
                        and current_version is not None
                        and current_version != int(record.reserved_version) - 1
                    ):
                        stale_reason = "reserved_version_gap"
                        cur.execute(
                            "UPDATE memory_mutations SET status = 'stale', last_error = %s, "
                            "updated_at = %s, completed_at = %s, lease_owner = NULL, "
                            "lease_expires_at = NULL WHERE operation_id = %s AND status = 'pending'",
                            (stale_reason, now, now, operation_id),
                        )
                    elif record.reserved_version is not None:
                        self._set_version_unlocked(
                            cur,
                            now_iso=now,
                            memory_id=record.memory_id,
                            user_id=mark_version.get("user_id", record.user_id),
                            version=int(record.reserved_version),
                            deleted=bool(mark_version.get("deleted", False)),
                            committed_result=result_json,
                        )
                    else:
                        self._apply_version_unlocked(
                            cur,
                            now_iso=now,
                            memory_id=mark_version["memory_id"],
                            user_id=mark_version["user_id"],
                            deleted=bool(mark_version.get("deleted", False)),
                            create=bool(mark_version.get("create", False)),
                            committed_result=result_json,
                        )
                if stale_reason is None:
                    tenant_version: Optional[int] = None
                    change_seq: Optional[int] = None
                    if mark_version is not None:
                        tenant_version, change_seq = self._record_tenant_change(
                            cur,
                            now=now,
                            user_id=str(mark_version.get("user_id", record.user_id)),
                            memory_id=str(mark_version.get("memory_id", record.memory_id)),
                            collection=mark_version.get("collection"),
                            operation=str(record.operation),
                            deleted=bool(mark_version.get("deleted", False)),
                        )
                    cur.execute(
                        """
                        UPDATE memory_mutations
                        SET status = 'completed', result = %s::jsonb, last_error = NULL,
                            completed_at = %s, updated_at = %s,
                            lease_owner = NULL, lease_expires_at = NULL
                        WHERE operation_id = %s AND status = 'pending'
                        RETURNING *
                        """,
                        (result_json, now, now, operation_id),
                    )
                    completed = self._operation_from_row(cur.fetchone())
                    if completed is not None:
                        completed.tenant_version = tenant_version
                        completed.change_seq = change_seq
        if lease_owner_conflict is not None:
            raise OperationLeaseError(operation_id, lease_owner_conflict)
        if lease_reason is not None:
            raise StaleOperationError(operation_id, lease_reason)
        if stale_reason is not None:
            raise StaleOperationError(operation_id, stale_reason)
        return completed

    def fail_operation(
        self,
        operation_id: str,
        error: str,
        *,
        retryable: bool = True,
        fencing_token: Optional[int] = None,
        owner: Optional[str] = None,
    ) -> Optional[MutationRecord]:
        status = "pending" if retryable else "failed"
        message = (error or "error")[:1000]
        if isinstance(error, type):  # defensive: accept exception class
            message = error.__name__[:1000]
        now = _utcnow()
        stale_reason: Optional[str] = None
        updated: Optional[MutationRecord] = None
        existing_record: Optional[MutationRecord] = None
        with self._pg_cursor(write=True) as cur:
            if not self._lock_operation_memory(cur, operation_id):
                return None
            cur.execute(
                "SELECT * FROM memory_mutations WHERE operation_id = %s FOR UPDATE",
                (operation_id,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            record = self._operation_from_row(row)
            if record.status in {"completed", "compensated", "stale"}:
                existing_record = record
            elif fencing_token is not None and record.fencing_token != int(fencing_token):
                stale_reason = "fencing_token_mismatch"
            elif (
                owner is not None and record.lease_owner is not None and record.lease_owner != owner
            ):
                stale_reason = "lease_owner_mismatch"
            else:
                cur.execute(
                    """
                    UPDATE memory_mutations
                    SET status = %s, attempts = attempts + 1, last_error = %s,
                        updated_at = %s, completed_at = NULL,
                        lease_owner = NULL, lease_expires_at = NULL
                    WHERE operation_id = %s AND status IN ('pending', 'failed')
                    RETURNING *
                    """,
                    (status, message, now, operation_id),
                )
                updated = self._operation_from_row(cur.fetchone())
        if stale_reason is not None:
            raise StaleOperationError(operation_id, stale_reason)
        return existing_record if existing_record is not None else updated

    def compensate_operation(
        self, operation_id: str, reason: str = "tombstoned_before_replay"
    ) -> Optional[MutationRecord]:
        now = _utcnow()
        with self._pg_cursor(write=True) as cur:
            if not self._lock_operation_memory(cur, operation_id):
                return None
            cur.execute(
                """
                UPDATE memory_mutations
                SET status = 'compensated', last_error = %s, updated_at = %s,
                    completed_at = %s, lease_owner = NULL, lease_expires_at = NULL
                WHERE operation_id = %s AND status IN ('pending', 'failed')
                RETURNING *
                """,
                (reason[:1000], now, now, operation_id),
            )
            row = cur.fetchone()
            if row is None:
                cur.execute(
                    "SELECT * FROM memory_mutations WHERE operation_id = %s", (operation_id,)
                )
                row = cur.fetchone()
            return self._operation_from_row(row) if row else None

    def get_operation(self, operation_id: str) -> Optional[MutationRecord]:
        with self._pg_cursor() as cur:
            cur.execute("SELECT * FROM memory_mutations WHERE operation_id = %s", (operation_id,))
            row = cur.fetchone()
            return self._operation_from_row(row) if row else None

    def get_operation_by_idempotency(
        self, user_id: str, idempotency_key: str
    ) -> Optional[MutationRecord]:
        with self._pg_cursor() as cur:
            cur.execute(
                "SELECT * FROM memory_mutations WHERE user_id = %s AND idempotency_key = %s",
                (user_id, idempotency_key),
            )
            row = cur.fetchone()
            return self._operation_from_row(row) if row else None

    def list_operations(
        self,
        *,
        status: Optional[str] = None,
        operation: Optional[str] = None,
        user_id: Optional[str] = None,
        memory_id: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[MutationRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        for column, value in (
            ("status", status),
            ("operation", operation),
            ("user_id", user_id),
            ("memory_id", memory_id),
        ):
            if value:
                params.append(value)
                clauses.append(f"{column} = %s")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([max(1, min(limit, 1000)), max(0, int(offset))])
        with self._pg_cursor() as cur:
            cur.execute(
                f"SELECT * FROM memory_mutations {where} "
                "ORDER BY updated_at DESC LIMIT %s OFFSET %s",
                tuple(params),
            )
            return [self._operation_from_row(row) for row in cur.fetchall()]

    def list_pending_operations(
        self, limit: int = 100, *, only_claimable: bool = False
    ) -> list[MutationRecord]:
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                "SELECT * FROM memory_mutations WHERE status = 'pending' "
                "ORDER BY updated_at ASC LIMIT %s FOR UPDATE SKIP LOCKED",
                (max(1, min(limit, 1000)),),
            )
            records = [self._operation_from_row(row) for row in cur.fetchall()]
        if only_claimable:
            now = _utcnow()
            records = [
                record
                for record in records
                if not (
                    record.lease_owner
                    and record.lease_expires_at
                    and record.lease_expires_at.astimezone(timezone.utc) > now
                )
            ]
        return records

    def add_tombstone(
        self,
        memory_id: str,
        user_id: str,
        reason: str = "deleted",
        *,
        operation_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        deleted_at: Optional[datetime] = None,
    ) -> TombstoneRecord:
        timestamp = deleted_at if deleted_at is not None else _utcnow()
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                """
                INSERT INTO memory_tombstones (
                    memory_id, user_id, reason, operation_id, metadata, deleted_at
                ) VALUES (%s, %s, %s, %s, %s::jsonb, %s)
                ON CONFLICT(memory_id) DO NOTHING
                """,
                (
                    memory_id,
                    user_id,
                    reason,
                    operation_id,
                    json.dumps(metadata or {}, default=str),
                    timestamp,
                ),
            )
            cur.execute("SELECT * FROM memory_tombstones WHERE memory_id = %s", (memory_id,))
            return self._tombstone_from_row(cur.fetchone())

    def is_tombstoned(self, memory_id: str) -> bool:
        with self._pg_cursor() as cur:
            cur.execute("SELECT 1 FROM memory_tombstones WHERE memory_id = %s", (memory_id,))
            return cur.fetchone() is not None

    def get_tombstone(self, memory_id: str) -> Optional[TombstoneRecord]:
        with self._pg_cursor() as cur:
            cur.execute("SELECT * FROM memory_tombstones WHERE memory_id = %s", (memory_id,))
            row = cur.fetchone()
            return self._tombstone_from_row(row) if row else None

    def list_tombstones(
        self,
        user_id: Optional[str] = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[TombstoneRecord]:
        bounded_limit = max(1, min(limit, 10000))
        bounded_offset = max(0, int(offset))
        with self._pg_cursor() as cur:
            if user_id is None:
                cur.execute(
                    "SELECT * FROM memory_tombstones ORDER BY deleted_at DESC LIMIT %s OFFSET %s",
                    (bounded_limit, bounded_offset),
                )
            else:
                cur.execute(
                    "SELECT * FROM memory_tombstones WHERE user_id = %s "
                    "ORDER BY deleted_at DESC LIMIT %s OFFSET %s",
                    (user_id, bounded_limit, bounded_offset),
                )
            return [self._tombstone_from_row(row) for row in cur.fetchall()]

    def set_tombstone_metadata(
        self, memory_id: str, metadata: dict[str, Any]
    ) -> Optional[TombstoneRecord]:
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                "UPDATE memory_tombstones SET metadata = %s::jsonb WHERE memory_id = %s "
                "RETURNING *",
                (json.dumps(metadata, default=str), memory_id),
            )
            row = cur.fetchone()
            return self._tombstone_from_row(row) if row else None

    def scrub_memory(
        self,
        memory_id: str,
        user_id: Optional[str] = None,
        *,
        exclude_operation_id: Optional[str] = None,
    ) -> dict[str, int]:
        now = _utcnow()
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                "SELECT operation_id, operation, status, payload FROM memory_mutations "
                "WHERE memory_id = %s FOR UPDATE",
                (memory_id,),
            )
            operations = 0
            for row in cur.fetchall():
                old_payload = _json(row["payload"], {})
                redacted: dict[str, Any] = {"redacted": True, "reason": "hard_forgotten"}
                if row["operation"] == "delete" and isinstance(old_payload, dict):
                    for key in ("collection", "reason", "mode"):
                        if key in old_payload:
                            redacted[key] = old_payload[key]
                redacted_json = json.dumps(redacted, default=str, sort_keys=True)
                if row["operation_id"] == exclude_operation_id and row["status"] == "pending":
                    cur.execute(
                        "UPDATE memory_mutations SET payload = %s::jsonb, result = NULL, "
                        "updated_at = %s WHERE operation_id = %s",
                        (redacted_json, now, row["operation_id"]),
                    )
                else:
                    cur.execute(
                        "UPDATE memory_mutations SET payload = %s::jsonb, result = NULL, "
                        "status = CASE WHEN status = 'pending' THEN 'compensated' ELSE status END, "
                        "last_error = CASE WHEN status IN ('pending', 'failed') THEN 'content_scrubbed' "
                        "ELSE last_error END, "
                        "completed_at = CASE WHEN status = 'pending' THEN %s ELSE completed_at END, "
                        "lease_owner = NULL, lease_expires_at = NULL, updated_at = %s "
                        "WHERE operation_id = %s",
                        (redacted_json, now, now, row["operation_id"]),
                    )
                operations += 1
            cur.execute(
                "UPDATE memory_entity_versions SET committed_result = NULL WHERE memory_id = %s",
                (memory_id,),
            )
            committed = int(cur.rowcount or 0)
            cur.execute(
                "UPDATE memory_tombstones SET metadata = %s::jsonb WHERE memory_id = %s",
                (json.dumps({"content_scrubbed": True}, sort_keys=True), memory_id),
            )
            tombstones = int(cur.rowcount or 0)
            batches_scrubbed = 0
            cur.execute(
                "SELECT batch_id, results, errors FROM memory_batches "
                "WHERE results::text LIKE %s OR errors::text LIKE %s FOR UPDATE",
                (f"%{memory_id}%", f"%{memory_id}%"),
            )
            for row in cur.fetchall():
                results = _json(row["results"], [])
                errors = _json(row["errors"], [])
                changed = False
                new_results = []
                for entry in results:
                    if isinstance(entry, dict) and str(entry.get("memory_id")) == str(memory_id):
                        changed = True
                        new_results.append(
                            {
                                "memory_id": memory_id,
                                "status": entry.get("status", "redacted"),
                                "content_scrubbed": True,
                            }
                        )
                    else:
                        new_results.append(entry)
                new_errors = []
                for entry in errors:
                    if isinstance(entry, dict) and str(entry.get("memory_id")) == str(memory_id):
                        changed = True
                        new_errors.append(
                            {
                                "memory_id": memory_id,
                                "error_type": entry.get("error_type", "redacted"),
                                "error": "content_scrubbed",
                            }
                        )
                    else:
                        new_errors.append(entry)
                if changed:
                    cur.execute(
                        "UPDATE memory_batches SET results = %s::jsonb, errors = %s::jsonb, "
                        "updated_at = %s WHERE batch_id = %s",
                        (
                            json.dumps(new_results, default=str),
                            json.dumps(new_errors, default=str),
                            now,
                            row["batch_id"],
                        ),
                    )
                    batches_scrubbed += 1
        return {
            "operations": operations,
            "committed_results": committed,
            "tombstones": tombstones,
            "batches": batches_scrubbed,
        }

    def find_content_references(
        self,
        needle: str,
        *,
        memory_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> dict[str, int]:
        escaped = str(needle).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{escaped}%"
        result = {
            "operations": 0,
            "batches": 0,
            "tombstones": 0,
            "committed_results": 0,
        }
        with self._pg_cursor() as cur:
            clauses = ["(payload::text LIKE %s ESCAPE '\\' OR result::text LIKE %s ESCAPE '\\')"]
            params: list[Any] = [pattern, pattern]
            if memory_id is not None:
                clauses.append("memory_id = %s")
                params.append(memory_id)
            if user_id is not None:
                clauses.append("user_id = %s")
                params.append(user_id)
            cur.execute(
                f"SELECT COUNT(*) AS count FROM memory_mutations WHERE {' AND '.join(clauses)}",
                tuple(params),
            )
            result["operations"] = int(cur.fetchone()["count"])
            batch_clauses = ["(results::text LIKE %s ESCAPE '\\' OR errors::text LIKE %s ESCAPE '\\')"]
            batch_params: list[Any] = [pattern, pattern]
            if user_id is not None:
                batch_clauses.append("user_id = %s")
                batch_params.append(user_id)
            cur.execute(
                "SELECT batch_id, user_id, results, errors FROM memory_batches WHERE "
                + " AND ".join(batch_clauses),
                tuple(batch_params),
            )
            batch_rows = cur.fetchall()
            batch_hits = 0
            for row in batch_rows:
                if user_id is not None and str(row["user_id"]) != str(user_id):
                    continue
                results = row["results"]
                errors = row["errors"]
                if isinstance(results, str):
                    results = json.loads(results)
                if isinstance(errors, str):
                    errors = json.loads(errors)
                entries = list(results or []) + list(errors or [])
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    if memory_id is not None and str(entry.get("memory_id")) != str(memory_id):
                        continue
                    if needle in json.dumps(entry, default=str):
                        batch_hits += 1
            result["batches"] = batch_hits
            tomb_clauses = ["metadata::text LIKE %s ESCAPE '\\'"]
            tomb_params: list[Any] = [pattern]
            if memory_id is not None:
                tomb_clauses.append("memory_id = %s")
                tomb_params.append(memory_id)
            if user_id is not None:
                tomb_clauses.append("user_id = %s")
                tomb_params.append(user_id)
            cur.execute(
                "SELECT COUNT(*) AS count FROM memory_tombstones WHERE "
                + " AND ".join(tomb_clauses),
                tuple(tomb_params),
            )
            result["tombstones"] = int(cur.fetchone()["count"])
            committed_clauses = ["committed_result::text LIKE %s ESCAPE '\\'"]
            committed_params: list[Any] = [pattern]
            if memory_id is not None:
                committed_clauses.append("memory_id = %s")
                committed_params.append(memory_id)
            if user_id is not None:
                committed_clauses.append("user_id = %s")
                committed_params.append(user_id)
            cur.execute(
                "SELECT COUNT(*) AS count FROM memory_entity_versions WHERE "
                + " AND ".join(committed_clauses),
                tuple(committed_params),
            )
            result["committed_results"] = int(cur.fetchone()["count"])
        return result

    def get_tombstone_ids(self, user_id: Optional[str] = None) -> set[str]:
        with self._pg_cursor() as cur:
            if user_id is None:
                cur.execute("SELECT memory_id FROM memory_tombstones")
            else:
                cur.execute(
                    "SELECT memory_id FROM memory_tombstones WHERE user_id = %s", (user_id,)
                )
            return {str(row["memory_id"]) for row in cur.fetchall()}

    def get_user_write_version(self, user_id: str) -> float:
        with self._pg_cursor() as cur:
            cur.execute(
                "SELECT version FROM memory_tenant_versions WHERE user_id = %s", (user_id,)
            )
            row = cur.fetchone()
            return float(row["version"]) if row is not None else 0.0

    def get_tombstoned_ids_among(
        self, memory_ids: list[str], user_id: Optional[str] = None
    ) -> set[str]:
        ids = [str(mid) for mid in dict.fromkeys(memory_ids)]
        if not ids:
            return set()
        found: set[str] = set()
        with self._pg_cursor() as cur:
            for start in range(0, len(ids), 400):
                chunk = ids[start : start + 400]
                params: list[Any] = list(chunk)
                clause = "memory_id = ANY(%s)"
                params = [chunk]
                if user_id is not None:
                    clause += " AND user_id = %s"
                    params.append(user_id)
                cur.execute(f"SELECT memory_id FROM memory_tombstones WHERE {clause}", tuple(params))
                found.update(str(row["memory_id"]) for row in cur.fetchall())
        return found

    def get_current_version(self, memory_id: str) -> int:
        with self._pg_cursor() as cur:
            cur.execute(
                "SELECT version FROM memory_entity_versions WHERE memory_id = %s", (memory_id,)
            )
            row = cur.fetchone()
            return int(row["version"]) if row else 0

    def get_entity_version(self, memory_id: str) -> Optional[EntityVersion]:
        with self._pg_cursor() as cur:
            cur.execute("SELECT * FROM memory_entity_versions WHERE memory_id = %s", (memory_id,))
            row = cur.fetchone()
            return self._version_from_row(row) if row else None

    def get_committed_result(self, memory_id: str) -> Optional[Any]:
        version = self.get_entity_version(memory_id)
        return version.committed_result if version is not None else None

    def _set_version_unlocked(
        self,
        cur: Any,
        *,
        now_iso: datetime | str,
        memory_id: str,
        user_id: str,
        version: int,
        deleted: bool = False,
        committed_result: Optional[str] = None,
    ) -> int:
        if isinstance(now_iso, str):
            now_dt = _parse_dt(now_iso) or _utcnow()
        else:
            now_dt = now_iso
        cur.execute("SELECT version FROM memory_entity_versions WHERE memory_id = %s", (memory_id,))
        row = cur.fetchone()
        if row is None:
            cur.execute(
                """
                INSERT INTO memory_entity_versions
                    (memory_id, user_id, version, deleted, updated_at, committed_result)
                VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                """,
                (memory_id, user_id, version, deleted, now_dt, committed_result),
            )
        else:
            cur.execute(
                """
                UPDATE memory_entity_versions
                SET version = %s, deleted = %s, updated_at = %s, user_id = %s,
                    committed_result = %s::jsonb
                WHERE memory_id = %s
                """,
                (version, deleted, now_dt, user_id, committed_result, memory_id),
            )
        return version

    def _apply_version_unlocked(
        self,
        cur: Any,
        *,
        now_iso: datetime | str,
        memory_id: str,
        user_id: str,
        deleted: bool = False,
        create: bool = False,
        committed_result: Optional[str] = None,
    ) -> int:
        cur.execute(
            "SELECT version FROM memory_entity_versions WHERE memory_id = %s FOR UPDATE",
            (memory_id,),
        )
        row = cur.fetchone()
        target = 1 if row is None else int(row["version"]) + 1
        return self._set_version_unlocked(
            cur,
            now_iso=now_iso,
            memory_id=memory_id,
            user_id=user_id,
            version=target,
            deleted=deleted,
            committed_result=committed_result,
        )

    def set_created_version(self, memory_id: str, user_id: str) -> int:
        with self._pg_cursor(write=True) as cur:
            self._lock_memory(cur, memory_id)
            return self._apply_version_unlocked(
                cur, now_iso=_utcnow(), memory_id=memory_id, user_id=user_id, create=True
            )

    def bump_version(
        self,
        memory_id: str,
        user_id: str,
        *,
        expected_version: Optional[int] = None,
        deleted: bool = False,
    ) -> int:
        with self._pg_cursor(write=True) as cur:
            self._lock_memory(cur, memory_id)
            cur.execute(
                "SELECT version FROM memory_entity_versions WHERE memory_id = %s FOR UPDATE",
                (memory_id,),
            )
            row = cur.fetchone()
            actual = int(row["version"]) if row else 0
            if expected_version is not None and expected_version != actual:
                raise VersionConflictError(memory_id, expected_version, actual)
            return self._apply_version_unlocked(
                cur,
                now_iso=_utcnow(),
                memory_id=memory_id,
                user_id=user_id,
                deleted=deleted,
            )

    def prune_terminal_operations(
        self, older_than_days: int = 30, *, now: Optional[datetime] = None
    ) -> int:
        if older_than_days <= 0:
            return 0
        cutoff = (now or _utcnow()) - timedelta(days=older_than_days)
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                "DELETE FROM memory_mutations WHERE status IN "
                "('completed', 'compensated', 'failed', 'stale') AND updated_at < %s",
                (cutoff,),
            )
            return int(cur.rowcount or 0)

    def prune_tombstones(self, older_than_days: int, *, now: Optional[datetime] = None) -> int:
        if older_than_days <= 0:
            return 0
        cutoff = (now or _utcnow()) - timedelta(days=older_than_days)
        deleted = 0
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                "SELECT memory_id, metadata FROM memory_tombstones "
                "WHERE deleted_at < %s FOR UPDATE",
                (cutoff,),
            )
            candidates = cur.fetchall()
            for row in candidates:
                memory_id = str(row["memory_id"])
                metadata = _json(row["metadata"], {})
                if metadata.get("content_scrubbed") is not True:
                    continue
                cur.execute(
                    "SELECT 1 FROM memory_mutations WHERE memory_id = %s AND status = 'pending'",
                    (memory_id,),
                )
                if cur.fetchone() is not None:
                    continue
                cur.execute(
                    "SELECT 1 FROM memory_mutations WHERE memory_id = %s AND "
                    "(result IS NOT NULL OR payload::text NOT LIKE %s)",
                    (memory_id, '%"redacted": true%'),
                )
                if cur.fetchone() is not None:
                    continue
                cur.execute("DELETE FROM memory_tombstones WHERE memory_id = %s", (memory_id,))
                deleted += 1
        return deleted

    def create_batch(
        self, batch_id: str, user_id: str, total: int, *, results: Optional[list] = None
    ) -> dict[str, Any]:
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                """
                INSERT INTO memory_batches (
                    batch_id, user_id, status, total, completed, failed, skipped,
                    results, errors, created_at, updated_at, completed_at
                ) VALUES (%s, %s, 'in_progress', %s, 0, 0, 0, %s::jsonb, '[]'::jsonb, NOW(), NOW(), NULL)
                ON CONFLICT(batch_id) DO UPDATE SET
                    user_id = EXCLUDED.user_id,
                    status = 'in_progress',
                    total = EXCLUDED.total,
                    completed = 0,
                    failed = 0,
                    skipped = 0,
                    results = EXCLUDED.results,
                    errors = '[]'::jsonb,
                    created_at = EXCLUDED.created_at,
                    updated_at = EXCLUDED.updated_at,
                    completed_at = NULL
                RETURNING *
                """,
                (
                    batch_id,
                    user_id,
                    max(0, int(total)),
                    json.dumps(results or [], default=str),
                ),
            )
            return self._row_to_batch(cur.fetchone())

    def update_batch(
        self,
        batch_id: str,
        *,
        completed_delta: int = 0,
        failed_delta: int = 0,
        skipped_delta: int = 0,
        add_result: Optional[dict[str, Any]] = None,
        add_result_list: Optional[list[dict[str, Any]]] = None,
        add_error: Optional[dict[str, Any]] = None,
        status: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        now = _utcnow()
        with self._pg_cursor(write=True) as cur:
            cur.execute("SELECT * FROM memory_batches WHERE batch_id = %s FOR UPDATE", (batch_id,))
            row = cur.fetchone()
            if row is None:
                return None
            results = _json(row["results"], [])
            if add_result_list:
                results.extend(add_result_list)
            if add_result:
                results.append(add_result)
            errors = _json(row["errors"], [])
            if add_error:
                errors.append(add_error)
            new_status = status or row["status"]
            completed_at = now if new_status in {"completed", "partial", "failed"} else None
            cur.execute(
                """
                UPDATE memory_batches
                SET status = %s, completed = completed + %s, failed = failed + %s,
                    skipped = skipped + %s, results = %s::jsonb, errors = %s::jsonb,
                    updated_at = %s, completed_at = COALESCE(%s, completed_at)
                WHERE batch_id = %s RETURNING *
                """,
                (
                    new_status,
                    int(completed_delta),
                    int(failed_delta),
                    int(skipped_delta),
                    json.dumps(results, default=str),
                    json.dumps(errors, default=str),
                    now,
                    completed_at,
                    batch_id,
                ),
            )
            return self._row_to_batch(cur.fetchone())

    def get_batch(self, batch_id: str) -> Optional[dict[str, Any]]:
        with self._pg_cursor() as cur:
            cur.execute("SELECT * FROM memory_batches WHERE batch_id = %s", (batch_id,))
            row = cur.fetchone()
            return self._row_to_batch(row) if row is not None else None

    def stats(self) -> dict[str, Any]:
        with self._pg_cursor() as cur:
            cur.execute("SELECT status, COUNT(*) AS count FROM memory_mutations GROUP BY status")
            op_rows = cur.fetchall()
            cur.execute("SELECT COUNT(*) AS count FROM memory_tombstones")
            tombstones = cur.fetchone()
            cur.execute("SELECT COUNT(*) AS count FROM memory_entity_versions")
            versions = cur.fetchone()
            return {
                "backend": "postgres",
                "path": f"{getattr(self.config, 'postgres_host', 'localhost')}:{getattr(self.config, 'postgres_port', 5432)}/{getattr(self.config, 'postgres_db', 'hippocampai')}",
                "operations_by_status": {str(r["status"]): int(r["count"]) for r in op_rows},
                "pending_operations": sum(
                    int(r["count"]) for r in op_rows if r["status"] == "pending"
                ),
                "tombstones": int(tombstones["count"]) if tombstones else 0,
                "entity_versions": int(versions["count"]) if versions else 0,
            }


class PostgresLifecycleStateStore(_PostgresPoolMixin, LifecycleStateStore):
    """PostgreSQL-backed versioned JSON lifecycle state (feedback/TMS/retention)."""

    def __init__(self, config: Any) -> None:
        self.config = config
        self.db_path = f"postgresql://{getattr(config, 'postgres_host', 'localhost')}:{getattr(config, 'postgres_port', 5432)}/{getattr(config, 'postgres_db', 'hippocampai')}"
        self._init_pool(config)
        with self._pg_cursor() as cur:
            cur.execute("SELECT to_regclass('public.lifecycle_state') AS table_name")
            row = cur.fetchone()
            if not row or row["table_name"] is None:
                raise RuntimeError(
                    "PostgreSQL metadata table 'lifecycle_state' is missing; run "
                    "'hippocampai-metadata migrate' first"
                )

    def put(
        self,
        namespace: str,
        key: str,
        payload: dict[str, Any],
        *,
        user_id: Optional[str] = None,
    ) -> None:
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                """
                INSERT INTO lifecycle_state (namespace, key, user_id, payload, updated_at)
                VALUES (%s, %s, %s, %s::jsonb, NOW())
                ON CONFLICT(namespace, key) DO UPDATE SET
                    user_id = EXCLUDED.user_id,
                    payload = EXCLUDED.payload,
                    updated_at = EXCLUDED.updated_at
                """,
                (namespace, key, user_id, json.dumps(payload, default=str)),
            )

    def update(
        self,
        namespace: str,
        key: str,
        mutator: Callable[[Optional[dict[str, Any]]], dict[str, Any]],
        *,
        user_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Atomic read-modify-write of one lifecycle JSON document."""
        digest = hashlib.sha256(f"{namespace}\0{key}".encode()).hexdigest()[:32]
        lock_key = int(digest, 16) % (2**63 - 1)
        with self._pg_cursor(write=True) as cur:
            cur.execute("SELECT pg_advisory_xact_lock(%s)", (lock_key,))
            cur.execute(
                "SELECT payload, user_id FROM lifecycle_state "
                "WHERE namespace = %s AND key = %s FOR UPDATE",
                (namespace, key),
            )
            row = cur.fetchone()
            existing = None
            if row is not None:
                value = row["payload"]
                existing = value if isinstance(value, dict) else _json(value, None)
            updated = mutator(existing)
            resolved_user = (
                user_id if user_id is not None else (row["user_id"] if row is not None else None)
            )
            cur.execute(
                """
                INSERT INTO lifecycle_state (namespace, key, user_id, payload, updated_at)
                VALUES (%s, %s, %s, %s::jsonb, NOW())
                ON CONFLICT(namespace, key) DO UPDATE SET
                    user_id = EXCLUDED.user_id,
                    payload = EXCLUDED.payload,
                    updated_at = EXCLUDED.updated_at
                """,
                (namespace, key, resolved_user, json.dumps(updated, default=str)),
            )
            return updated

    def get(self, namespace: str, key: str) -> Optional[dict[str, Any]]:
        with self._pg_cursor() as cur:
            cur.execute(
                "SELECT payload FROM lifecycle_state WHERE namespace = %s AND key = %s",
                (namespace, key),
            )
            row = cur.fetchone()
            if not row:
                return None
            value = row["payload"]
            if isinstance(value, dict):
                return value
            try:
                return json.loads(value)
            except (TypeError, ValueError):
                return None

    def list(self, namespace: str, *, user_id: Optional[str] = None) -> dict[str, dict[str, Any]]:
        with self._pg_cursor() as cur:
            if user_id is None:
                cur.execute(
                    "SELECT key, payload FROM lifecycle_state WHERE namespace = %s", (namespace,)
                )
            else:
                cur.execute(
                    "SELECT key, payload FROM lifecycle_state "
                    "WHERE namespace = %s AND user_id = %s",
                    (namespace, user_id),
                )
            result: dict[str, dict[str, Any]] = {}
            for row in cur.fetchall():
                value = row["payload"]
                result[str(row["key"])] = value if isinstance(value, dict) else json.loads(value)
            return result

    def delete(self, namespace: str, key: str) -> bool:
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                "DELETE FROM lifecycle_state WHERE namespace = %s AND key = %s",
                (namespace, key),
            )
            return bool(cur.rowcount)

    def delete_user(self, namespace: str, user_id: str) -> int:
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                "DELETE FROM lifecycle_state WHERE namespace = %s AND user_id = %s",
                (namespace, user_id),
            )
            return int(cur.rowcount or 0)

    def delete_all_user_state(self, user_id: str) -> int:
        """Erase every lifecycle-state row owned by *user_id* across namespaces."""
        with self._pg_cursor(write=True) as cur:
            cur.execute(
                "DELETE FROM lifecycle_state WHERE user_id = %s", (user_id,)
            )
            return int(cur.rowcount or 0)

    def find_content_references(
        self,
        needle: str,
        *,
        namespace: Optional[str] = None,
        user_id: Optional[str] = None,
        memory_id: Optional[str] = None,
    ) -> int:
        escaped = str(needle).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{escaped}%"
        clauses = ["payload::text LIKE %s ESCAPE '\\'"]
        params: list[Any] = [pattern]
        if namespace is not None:
            clauses.append("namespace = %s")
            params.append(namespace)
        if user_id is not None:
            clauses.append("user_id = %s")
            params.append(user_id)
        if memory_id is not None:
            clauses.append("(key = %s OR payload::text LIKE %s ESCAPE '\\')")
            params.extend([memory_id, f'%"memory_id"%{escaped}%'])
        with self._pg_cursor() as cur:
            cur.execute(
                f"SELECT key, payload FROM lifecycle_state WHERE {' AND '.join(clauses)}",
                tuple(params),
            )
            rows = cur.fetchall()
        if memory_id is None:
            return len(rows)
        matched = 0
        for row in rows:
            if str(row["key"]) == str(memory_id):
                matched += 1
                continue
            payload = row["payload"]
            if isinstance(payload, dict) and str(payload.get("memory_id")) == str(memory_id):
                matched += 1
        return matched

    def purge_memory_state(self, memory_id: str) -> dict[str, int]:
        removed: dict[str, int] = {}
        namespaces = (
            "memory_access",
            "feedback",
            "feedback_events",
            "tms_belief",
            "tms_contradiction",
            "deletion_visibility",
        )
        with self._pg_cursor(write=True) as cur:
            for namespace in namespaces:
                cur.execute(
                    "DELETE FROM lifecycle_state WHERE namespace = %s AND key = %s",
                    (namespace, memory_id),
                )
                removed[namespace] = int(cur.rowcount or 0)
        return removed

    def stats(self) -> dict[str, int]:
        with self._pg_cursor() as cur:
            cur.execute(
                "SELECT namespace, COUNT(*) AS count FROM lifecycle_state GROUP BY namespace"
            )
            return {str(row["namespace"]): int(row["count"]) for row in cur.fetchall()}


def create_mutation_store(config: Any) -> MutationStore:
    """Return SQLite or PostgreSQL mutation store according to DB_TYPE."""
    if str(getattr(config, "db_type", "sqlite")).lower() == "postgres":
        return PostgresMutationStore(config)
    return MutationStore(config.sqlite_path)


def create_lifecycle_state_store(config: Any) -> LifecycleStateStore:
    """Return SQLite or PostgreSQL lifecycle store according to DB_TYPE."""
    if str(getattr(config, "db_type", "sqlite")).lower() == "postgres":
        return PostgresLifecycleStateStore(config)
    return LifecycleStateStore(config.sqlite_path)
