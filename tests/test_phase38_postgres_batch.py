"""PostgreSQL true-transaction batch mutation integration test (skips without PG)."""

from __future__ import annotations

import os
import uuid
from types import SimpleNamespace

import pytest

from hippocampai.consistency import create_mutation_store
from hippocampai.consistency.errors import StaleOperationError
from hippocampai.deployment.metadata import migrate_metadata

pytestmark = pytest.mark.integration


def _pg_config() -> SimpleNamespace | None:
    host = os.getenv("POSTGRES_TEST_HOST") or os.getenv("POSTGRES_HOST")
    if not host or host not in {"127.0.0.1", "localhost"}:
        return None
    return SimpleNamespace(
        db_type="postgres",
        postgres_host=host,
        postgres_port=int(
            os.getenv("POSTGRES_TEST_PORT") or os.getenv("POSTGRES_PORT") or 5432
        ),
        postgres_db=os.getenv("POSTGRES_TEST_DB")
        or os.getenv("POSTGRES_DB")
        or "hippocampai",
        postgres_user=os.getenv("POSTGRES_TEST_USER")
        or os.getenv("POSTGRES_USER")
        or "hippocampai",
        postgres_password=os.getenv("POSTGRES_TEST_PASSWORD")
        or os.getenv("POSTGRES_PASSWORD")
        or "",
        sqlite_path="unused.db",
    )


def test_postgres_batch_mutations_atomic_rollback_and_idempotent_completion():
    config = _pg_config()
    if config is None:
        pytest.skip("POSTGRES_TEST_HOST/POSTGRES_HOST not configured")
    pytest.importorskip("psycopg2")
    migrate_metadata(config)
    store = create_mutation_store(config)
    token = uuid.uuid4().hex[:10]
    user = f"phase38-pg-{token}"

    def _requests(prefix: str, count: int, lease_seconds: float):
        return [
            {
                "user_id": user,
                "memory_id": f"{prefix}-{token}-{index}",
                "payload": {"text": f"value-{index}"},
                "claim_owner": f"owner-{prefix}",
                "lease_seconds": lease_seconds,
                "batch_id": f"batch-{prefix}",
            }
            for index in range(count)
        ]

    try:
        assert store.batch_mutations_supported is True
        # Baseline successful batch: unique reserved versions, contiguous
        # tenant events and one atomic commit.
        records = store.begin_create_operations_batch(_requests("ok", 3, 30.0))
        assert [record.reserved_version for record in records] == [1, 1, 1]
        assert [record.fencing_token for record in records] == [1, 1, 1]
        completions = [
            {
                "operation_id": record.operation_id,
                "result": {"id": record.memory_id, "user_id": user},
                "mark_version": {
                    "memory_id": record.memory_id,
                    "user_id": user,
                    "collection": "facts",
                    "create": True,
                    "deleted": False,
                },
                "fencing_token": record.fencing_token,
                "owner": "owner-ok",
            }
            for record in records
        ]
        completed = store.complete_operations_batch(completions)
        assert [record.status for record in completed] == ["completed"] * 3
        assert [store.get_current_version(record.memory_id) for record in records] == [1, 1, 1]
        assert store.get_user_write_version(user) == 3.0
        events = store.get_change_events_since(user, 0)
        assert [event["version"] for event in events] == [1, 2, 3]
        repeated = store.complete_operations_batch(completions)
        assert [record.status for record in repeated] == ["completed"] * 3
        assert store.get_user_write_version(user) == 3.0
        assert len(store.get_change_events_since(user, 0)) == 3

        # Expired lease in a later batch rolls back all completions and leaves
        # versions + change log untouched (true transaction, not compensated).
        expiring = store.begin_create_operations_batch(_requests("expired", 2, 30.0))
        with store._pg_cursor(write=True) as cur:
            from datetime import datetime, timedelta, timezone

            cur.execute(
                "UPDATE memory_mutations SET lease_expires_at = %s "
                "WHERE operation_id = ANY(%s)",
                (
                    datetime.now(timezone.utc) - timedelta(seconds=5),
                    [record.operation_id for record in expiring],
                ),
            )
        with pytest.raises(StaleOperationError):
            store.complete_operations_batch(
                [
                    {
                        "operation_id": record.operation_id,
                        "result": {"id": record.memory_id},
                        "mark_version": {
                            "memory_id": record.memory_id,
                            "user_id": user,
                            "collection": "facts",
                            "create": True,
                            "deleted": False,
                        },
                        "fencing_token": record.fencing_token,
                        "owner": "owner-expired",
                    }
                    for record in expiring
                ]
            )
        assert [store.get_current_version(record.memory_id) for record in expiring] == [0, 0]
        assert store.get_user_write_version(user) == 3.0
        assert len(store.get_change_events_since(user, 0)) == 3

        # Stale fencing token rolls back the whole batch as well.
        leased = store.begin_create_operations_batch(_requests("stale", 2, 30.0))
        with pytest.raises(StaleOperationError):
            store.complete_operations_batch(
                [
                    {
                        "operation_id": leased[0].operation_id,
                        "result": {"id": leased[0].memory_id},
                        "mark_version": {
                            "memory_id": leased[0].memory_id,
                            "user_id": user,
                            "collection": "facts",
                            "create": True,
                            "deleted": False,
                        },
                        "fencing_token": leased[0].fencing_token,
                        "owner": "owner-stale",
                    },
                    {
                        "operation_id": leased[1].operation_id,
                        "result": {"id": leased[1].memory_id},
                        "mark_version": {
                            "memory_id": leased[1].memory_id,
                            "user_id": user,
                            "collection": "facts",
                            "create": True,
                            "deleted": False,
                        },
                        "fencing_token": 999,
                        "owner": "owner-stale",
                    },
                ]
            )
        assert [store.get_current_version(record.memory_id) for record in leased] == [0, 0]
        assert store.get_user_write_version(user) == 3.0
    finally:
        try:
            with store._pg_cursor(write=True) as cur:
                cur.execute(
                    "DELETE FROM memory_mutations WHERE user_id = %s", (user,)
                )
                cur.execute("DELETE FROM memory_tombstones WHERE user_id = %s", (user,))
                cur.execute(
                    "DELETE FROM memory_change_log WHERE user_id = %s", (user,)
                )
                cur.execute(
                    "DELETE FROM memory_tenant_versions WHERE user_id = %s", (user,)
                )
                cur.execute(
                    "DELETE FROM memory_entity_versions WHERE memory_id LIKE %s",
                    (f"%-{token}-%",),
                )
        finally:
            store.close()
