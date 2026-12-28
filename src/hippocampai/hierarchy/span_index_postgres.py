"""Shared PostgreSQL coordination for multi-instance child-span generations.

SQLite remains the standalone/default durable state store (checkpoints, outbox,
rebuild progress). Distributed PostgreSQL deployments use this lightweight
transactional registry as the shared authority for scope signatures, leases /
fencing tokens, checkpoints and published index generations so independent
application instances cannot publish conflicting generations or concurrently
mutate the same scope. Outbox and rebuild-job progress remain local derived
state and are rebuilt from the shared durable mutation log on demand.
"""

from __future__ import annotations

import hashlib
import logging
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator, Optional

from hippocampai.hierarchy.span_index_state import (
    SpanIndexModelMismatch,
    SpanIndexStateConflict,
    SpanIndexStateStore,
)

logger = logging.getLogger(__name__)

_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS span_index_coordination (
    user_id TEXT NOT NULL,
    collection TEXT NOT NULL,
    backend TEXT NOT NULL DEFAULT 'qdrant',
    span_collection TEXT NOT NULL,
    model_id TEXT NOT NULL,
    dimension INTEGER NOT NULL,
    index_schema_version INTEGER NOT NULL DEFAULT 1,
    applied_version BIGINT NOT NULL DEFAULT 0,
    initialized BOOLEAN NOT NULL DEFAULT FALSE,
    lease_owner TEXT,
    lease_expires_at TIMESTAMPTZ,
    fencing_token BIGINT NOT NULL DEFAULT 0,
    published_generation BIGINT NOT NULL DEFAULT 0,
    generation_counter BIGINT NOT NULL DEFAULT 0,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (user_id, collection, backend)
);
"""


def _scope_lock_key(user_id: str, collection: str, backend: str) -> int:
    digest = hashlib.sha256(
        f"span-index:{user_id}:{collection}:{backend}".encode()
    ).hexdigest()[:16]
    return int(digest, 16) % (2**63 - 1)


def _iso(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    return str(value)


def _parse(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc)
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


class PostgresSpanCoordination:
    """Shared transactional scope lease/generation registry in PostgreSQL."""

    def __init__(self, config: Any) -> None:
        try:
            from psycopg2.extras import RealDictCursor
            from psycopg2.pool import ThreadedConnectionPool
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "psycopg2 is required for PostgreSQL span-index coordination; "
                "install with pip install 'hippocampai[postgres]'"
            ) from exc
        self.config = config
        self._RealDictCursor = RealDictCursor
        self._pool = ThreadedConnectionPool(
            1,
            8,
            host=str(getattr(config, "postgres_host", "localhost")),
            port=int(getattr(config, "postgres_port", 5432)),
            dbname=str(getattr(config, "postgres_db", "hippocampai")),
            user=str(getattr(config, "postgres_user", "hippocampai")),
            password=str(getattr(config, "postgres_password", "")),
            connect_timeout=10,
        )
        self._ensure_table()

    @contextmanager
    def _cursor(self, *, write: bool = True) -> Iterator[Any]:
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

    def _ensure_table(self) -> None:
        with self._cursor(write=True) as cur:
            cur.execute(_TABLE_SQL)

    def close(self) -> None:
        pool = getattr(self, "_pool", None)
        if pool is not None:
            try:
                pool.closeall()
            finally:
                self._pool = None

    @staticmethod
    def _row(row: Any) -> Optional[dict[str, Any]]:
        if row is None:
            return None
        return {
            "user_id": str(row["user_id"]),
            "collection": str(row["collection"]),
            "backend": str(row["backend"]),
            "span_collection": str(row["span_collection"]),
            "model_id": str(row["model_id"]),
            "dimension": int(row["dimension"]),
            "index_schema_version": int(row["index_schema_version"] or 1),
            "applied_version": int(row["applied_version"] or 0),
            "initialized": bool(row["initialized"]),
            "lease_owner": row["lease_owner"],
            "lease_expires_at": _iso(row["lease_expires_at"]),
            "fencing_token": int(row["fencing_token"] or 0),
            "published_generation": int(row["published_generation"] or 0),
            "generation_counter": int(row["generation_counter"] or 0),
            "updated_at": _iso(row["updated_at"]),
        }

    def get_scope_state(
        self, user_id: str, collection: str, *, backend: str = "qdrant"
    ) -> Optional[dict[str, Any]]:
        with self._cursor(write=False) as cur:
            cur.execute(
                "SELECT * FROM span_index_coordination "
                "WHERE user_id = %s AND collection = %s AND backend = %s",
                (user_id, collection, backend),
            )
            return self._row(cur.fetchone())

    def ensure_scope_signature(
        self,
        user_id: str,
        collection: str,
        *,
        backend: str = "qdrant",
        span_collection: str,
        model_id: str,
        dimension: int,
        schema_version: int = 1,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        with self._cursor() as cur:
            cur.execute(
                "SELECT pg_advisory_xact_lock(%s)",
                (_scope_lock_key(user_id, collection, backend),),
            )
            cur.execute(
                "SELECT * FROM span_index_coordination "
                "WHERE user_id = %s AND collection = %s AND backend = %s FOR UPDATE",
                (user_id, collection, backend),
            )
            row = cur.fetchone()
            changed = False
            previous = None
            if row is None:
                cur.execute(
                    """
                    INSERT INTO span_index_coordination (
                        user_id, collection, backend, span_collection, model_id,
                        dimension, index_schema_version, applied_version, initialized,
                        fencing_token, published_generation, generation_counter, updated_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, 0, FALSE, 0, 0, 0, %s)
                    """,
                    (
                        user_id,
                        collection,
                        backend,
                        span_collection,
                        model_id,
                        int(dimension),
                        int(schema_version),
                        now,
                    ),
                )
            else:
                existing = self._row(row)
                same = bool(
                    existing
                    and existing["span_collection"] == span_collection
                    and existing["model_id"] == model_id
                    and existing["dimension"] == int(dimension)
                    and existing["index_schema_version"] == int(schema_version)
                )
                if not same:
                    changed = True
                    previous = existing
                    cur.execute(
                        """
                        UPDATE span_index_coordination
                        SET span_collection = %s, model_id = %s, dimension = %s,
                            index_schema_version = %s, applied_version = 0,
                            initialized = FALSE, published_generation = 0,
                            generation_counter = 0, lease_owner = NULL,
                            lease_expires_at = NULL,
                            fencing_token = fencing_token + 1, updated_at = %s
                        WHERE user_id = %s AND collection = %s AND backend = %s
                        """,
                        (
                            span_collection,
                            model_id,
                            int(dimension),
                            int(schema_version),
                            now,
                            user_id,
                            collection,
                            backend,
                        ),
                    )
            cur.execute(
                "SELECT * FROM span_index_coordination "
                "WHERE user_id = %s AND collection = %s AND backend = %s",
                (user_id, collection, backend),
            )
            state = self._row(cur.fetchone())
        assert state is not None
        return {**state, "signature_changed": changed, "previous": previous}

    def validate_scope_signature(
        self,
        user_id: str,
        collection: str,
        *,
        backend: str = "qdrant",
        span_collection: str,
        model_id: str,
        dimension: int,
        schema_version: Optional[int] = None,
    ) -> dict[str, Any]:
        state = self.get_scope_state(user_id, collection, backend=backend)
        if state is None:
            raise SpanIndexModelMismatch(
                f"No span index state registered for {user_id}/{collection}"
            )
        schema_ok = schema_version is None or state["index_schema_version"] == int(
            schema_version
        )
        if (
            state["span_collection"] != span_collection
            or state["model_id"] != model_id
            or state["dimension"] != int(dimension)
            or not schema_ok
        ):
            raise SpanIndexModelMismatch(
                f"Span index signature mismatch for {user_id}/{collection}"
            )
        return state

    def _validate_tx(
        self,
        row: Any,
        *,
        owner: Optional[str],
        fencing_token: Optional[int],
        now: datetime,
    ) -> None:
        expiry = _parse(row["lease_expires_at"])
        if owner is not None or fencing_token is not None:
            if (
                row["lease_owner"] != owner
                or int(row["fencing_token"] or 0) != int(fencing_token or 0)
            ):
                raise SpanIndexStateConflict(
                    "Stale span index lease/fencing token"
                )
            if expiry is None or expiry <= now:
                raise SpanIndexStateConflict("Span index lease expired")

    def acquire_scope_lease(
        self,
        user_id: str,
        collection: str,
        owner: str,
        *,
        backend: str = "qdrant",
        lease_seconds: float = 30.0,
    ) -> int:
        now = datetime.now(timezone.utc)
        expiry = now + timedelta(seconds=max(0.001, float(lease_seconds)))
        with self._cursor() as cur:
            cur.execute(
                "SELECT pg_advisory_xact_lock(%s)",
                (_scope_lock_key(user_id, collection, backend),),
            )
            cur.execute(
                "SELECT * FROM span_index_coordination "
                "WHERE user_id = %s AND collection = %s AND backend = %s FOR UPDATE",
                (user_id, collection, backend),
            )
            row = cur.fetchone()
            if row is None:
                raise SpanIndexStateConflict(
                    f"Span index scope {user_id}/{collection} is not registered"
                )
            existing_expiry = _parse(row["lease_expires_at"])
            if (
                row["lease_owner"]
                and existing_expiry is not None
                and existing_expiry > now
                and row["lease_owner"] != owner
            ):
                from hippocampai.hierarchy.span_index_state import SpanIndexLeaseError

                raise SpanIndexLeaseError(
                    f"Span index scope {user_id}/{collection} is leased by "
                    f"{row['lease_owner']}"
                )
            token = int(row["fencing_token"] or 0) + 1
            cur.execute(
                """
                UPDATE span_index_coordination
                SET lease_owner = %s, lease_expires_at = %s, fencing_token = %s,
                    updated_at = %s
                WHERE user_id = %s AND collection = %s AND backend = %s
                """,
                (owner, expiry, token, now, user_id, collection, backend),
            )
        return token

    def validate_scope_lease(
        self,
        user_id: str,
        collection: str,
        *,
        owner: str,
        fencing_token: int,
        backend: str = "qdrant",
    ) -> dict[str, Any]:
        with self._cursor(write=False) as cur:
            cur.execute(
                "SELECT * FROM span_index_coordination "
                "WHERE user_id = %s AND collection = %s AND backend = %s",
                (user_id, collection, backend),
            )
            row = cur.fetchone()
            if row is None:
                raise SpanIndexStateConflict(
                    f"Span index scope {user_id}/{collection} is not registered"
                )
            self._validate_tx(
                row,
                owner=owner,
                fencing_token=fencing_token,
                now=datetime.now(timezone.utc),
            )
            state = self._row(row)
        assert state is not None
        return state

    def renew_scope_lease(
        self,
        user_id: str,
        collection: str,
        *,
        owner: str,
        fencing_token: int,
        lease_seconds: float = 30.0,
        backend: str = "qdrant",
    ) -> bool:
        now = datetime.now(timezone.utc)
        expiry = now + timedelta(seconds=max(0.001, float(lease_seconds)))
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM span_index_coordination "
                "WHERE user_id = %s AND collection = %s AND backend = %s FOR UPDATE",
                (user_id, collection, backend),
            )
            row = cur.fetchone()
            if row is None:
                raise SpanIndexStateConflict(
                    f"Span index scope {user_id}/{collection} is not registered"
                )
            self._validate_tx(
                row, owner=owner, fencing_token=fencing_token, now=now
            )
            cur.execute(
                """
                UPDATE span_index_coordination
                SET lease_expires_at = %s, updated_at = %s
                WHERE user_id = %s AND collection = %s AND backend = %s
                """,
                (expiry, now, user_id, collection, backend),
            )
        return True

    def release_scope_lease(
        self,
        user_id: str,
        collection: str,
        *,
        owner: str,
        fencing_token: int,
        backend: str = "qdrant",
    ) -> bool:
        now = datetime.now(timezone.utc)
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM span_index_coordination "
                "WHERE user_id = %s AND collection = %s AND backend = %s FOR UPDATE",
                (user_id, collection, backend),
            )
            row = cur.fetchone()
            if row is None:
                return False
            if (
                row["lease_owner"] != owner
                or int(row["fencing_token"] or 0) != int(fencing_token)
            ):
                return False
            cur.execute(
                """
                UPDATE span_index_coordination
                SET lease_owner = NULL, lease_expires_at = NULL, updated_at = %s
                WHERE user_id = %s AND collection = %s AND backend = %s
                """,
                (now, user_id, collection, backend),
            )
        return True

    def apply_checkpoint(
        self,
        user_id: str,
        collection: str,
        *,
        expected_previous_version: Optional[int],
        new_version: int,
        initialized: bool = True,
        owner: Optional[str] = None,
        fencing_token: Optional[int] = None,
        backend: str = "qdrant",
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        target = max(0, int(new_version))
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM span_index_coordination "
                "WHERE user_id = %s AND collection = %s AND backend = %s FOR UPDATE",
                (user_id, collection, backend),
            )
            row = cur.fetchone()
            if row is None:
                raise SpanIndexStateConflict(
                    f"Span index scope {user_id}/{collection} is not registered"
                )
            self._validate_tx(
                row, owner=owner, fencing_token=fencing_token, now=now
            )
            previous = int(row["applied_version"] or 0)
            was_initialized = bool(row["initialized"])
            if expected_previous_version is not None:
                expected = max(0, int(expected_previous_version))
                if was_initialized and previous != expected:
                    raise SpanIndexStateConflict(
                        f"Span checkpoint for {user_id}/{collection} is {previous}, "
                        f"expected {expected}"
                    )
                if not was_initialized and expected != 0:
                    raise SpanIndexStateConflict(
                        f"Span checkpoint for {user_id}/{collection} is uninitialized"
                    )
            if was_initialized and target <= previous and initialized:
                raise SpanIndexStateConflict(
                    f"Span checkpoint for {user_id}/{collection} must advance past {previous}"
                )
            cur.execute(
                """
                UPDATE span_index_coordination
                SET applied_version = %s, initialized = %s, lease_owner = NULL,
                    lease_expires_at = NULL, updated_at = %s
                WHERE user_id = %s AND collection = %s AND backend = %s
                """,
                (target, bool(initialized), now, user_id, collection, backend),
            )
            cur.execute(
                "SELECT * FROM span_index_coordination "
                "WHERE user_id = %s AND collection = %s AND backend = %s",
                (user_id, collection, backend),
            )
            state = self._row(cur.fetchone())
        assert state is not None
        return state

    def begin_rebuild_generation(
        self,
        user_id: str,
        collection: str,
        *,
        owner: str,
        fencing_token: int,
        backend: str = "qdrant",
    ) -> int:
        now = datetime.now(timezone.utc)
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM span_index_coordination "
                "WHERE user_id = %s AND collection = %s AND backend = %s FOR UPDATE",
                (user_id, collection, backend),
            )
            row = cur.fetchone()
            if row is None:
                raise SpanIndexStateConflict(
                    f"Span index scope {user_id}/{collection} is not registered"
                )
            self._validate_tx(
                row, owner=owner, fencing_token=fencing_token, now=now
            )
            generation = int(row["generation_counter"] or 0) + 1
            cur.execute(
                """
                UPDATE span_index_coordination
                SET generation_counter = %s, updated_at = %s
                WHERE user_id = %s AND collection = %s AND backend = %s
                """,
                (generation, now, user_id, collection, backend),
            )
        return generation

    def publish_rebuild_generation(
        self,
        user_id: str,
        collection: str,
        *,
        owner: str,
        fencing_token: int,
        generation: int,
        applied_version: int,
        backend: str = "qdrant",
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM span_index_coordination "
                "WHERE user_id = %s AND collection = %s AND backend = %s FOR UPDATE",
                (user_id, collection, backend),
            )
            row = cur.fetchone()
            if row is None:
                raise SpanIndexStateConflict(
                    f"Span index scope {user_id}/{collection} is not registered"
                )
            self._validate_tx(
                row, owner=owner, fencing_token=fencing_token, now=now
            )
            previous_generation = int(row["published_generation"] or 0)
            if int(generation) <= previous_generation and bool(row["initialized"]):
                raise SpanIndexStateConflict(
                    f"Span rebuild generation {generation} <= published "
                    f"{previous_generation} for {user_id}/{collection}"
                )
            cur.execute(
                """
                UPDATE span_index_coordination
                SET published_generation = %s, applied_version = %s,
                    initialized = TRUE, lease_owner = NULL, lease_expires_at = NULL,
                    updated_at = %s
                WHERE user_id = %s AND collection = %s AND backend = %s
                """,
                (
                    int(generation),
                    max(0, int(applied_version)),
                    now,
                    user_id,
                    collection,
                    backend,
                ),
            )
            cur.execute(
                "SELECT * FROM span_index_coordination "
                "WHERE user_id = %s AND collection = %s AND backend = %s",
                (user_id, collection, backend),
            )
            state = self._row(cur.fetchone())
        assert state is not None
        return {**state, "previous_generation": previous_generation}

    def invalidate_scope(
        self,
        user_id: str,
        collection: str,
        *,
        backend: str = "qdrant",
        owner: Optional[str] = None,
        fencing_token: Optional[int] = None,
    ) -> None:
        now = datetime.now(timezone.utc)
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM span_index_coordination "
                "WHERE user_id = %s AND collection = %s AND backend = %s FOR UPDATE",
                (user_id, collection, backend),
            )
            row = cur.fetchone()
            if row is None:
                raise SpanIndexStateConflict(
                    f"Span index scope {user_id}/{collection} is not registered"
                )
            self._validate_tx(
                row, owner=owner, fencing_token=fencing_token, now=now
            )
            cur.execute(
                """
                UPDATE span_index_coordination
                SET applied_version = 0, initialized = FALSE,
                    published_generation = 0, lease_owner = NULL,
                    lease_expires_at = NULL, fencing_token = fencing_token + 1,
                    updated_at = %s
                WHERE user_id = %s AND collection = %s AND backend = %s
                """,
                (now, user_id, collection, backend),
            )

    def invalidate_backend(
        self, *, backend: str = "qdrant", span_collection: str
    ) -> int:
        now = datetime.now(timezone.utc)
        with self._cursor() as cur:
            cur.execute(
                """
                UPDATE span_index_coordination
                SET applied_version = 0, initialized = FALSE,
                    published_generation = 0, lease_owner = NULL,
                    lease_expires_at = NULL, fencing_token = fencing_token + 1,
                    updated_at = %s
                WHERE backend = %s AND span_collection = %s
                """,
                (now, backend, span_collection),
            )
            return int(cur.rowcount or 0)

    def delete_scope_state(
        self, user_id: str, collection: Optional[str] = None
    ) -> int:
        with self._cursor() as cur:
            if collection is None:
                cur.execute(
                    "DELETE FROM span_index_coordination WHERE user_id = %s",
                    (user_id,),
                )
            else:
                cur.execute(
                    "DELETE FROM span_index_coordination "
                    "WHERE user_id = %s AND collection = %s",
                    (user_id, collection),
                )
            return int(cur.rowcount or 0)


class CoordinatedSpanIndexStateStore(SpanIndexStateStore):
    """SQLite span state augmented with shared PostgreSQL scope authority."""

    def __init__(self, db_path: str, coordinator: PostgresSpanCoordination) -> None:
        super().__init__(db_path)
        self.coordinator = coordinator

    def close(self) -> None:
        try:
            super().close()
        finally:
            self.coordinator.close()

    def _mirror(self, state: dict[str, Any]) -> None:
        now = state.get("updated_at") or datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT INTO span_sync_state (
                        user_id, collection, backend, span_collection, model_id,
                        dimension, applied_version, initialized, lease_owner,
                        lease_expires_at, fencing_token, index_schema_version,
                        published_generation, generation_counter, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(user_id, collection, backend) DO UPDATE SET
                        span_collection = excluded.span_collection,
                        model_id = excluded.model_id,
                        dimension = excluded.dimension,
                        applied_version = excluded.applied_version,
                        initialized = excluded.initialized,
                        lease_owner = excluded.lease_owner,
                        lease_expires_at = excluded.lease_expires_at,
                        fencing_token = excluded.fencing_token,
                        index_schema_version = excluded.index_schema_version,
                        published_generation = excluded.published_generation,
                        generation_counter = excluded.generation_counter,
                        updated_at = excluded.updated_at
                    """,
                    (
                        state["user_id"],
                        state["collection"],
                        state["backend"],
                        state["span_collection"],
                        state["model_id"],
                        int(state["dimension"]),
                        int(state.get("applied_version") or 0),
                        1 if state.get("initialized") else 0,
                        state.get("lease_owner"),
                        state.get("lease_expires_at"),
                        int(state.get("fencing_token") or 0),
                        int(state.get("index_schema_version") or 1),
                        int(state.get("published_generation") or 0),
                        int(state.get("generation_counter") or 0),
                        now,
                    ),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def get_scope_state(
        self, user_id: str, collection: str, *, backend: str = "qdrant"
    ) -> Optional[dict[str, Any]]:
        shared = self.coordinator.get_scope_state(
            user_id, collection, backend=backend
        )
        if shared is None:
            return None
        local = super().get_scope_state(user_id, collection, backend=backend) or {}
        return {
            **local,
            **shared,
            "last_error": local.get("last_error"),
            "last_sync_at": local.get("last_sync_at"),
            "updated_at": shared.get("updated_at") or local.get("updated_at"),
        }

    def ensure_scope_signature(
        self,
        user_id: str,
        collection: str,
        *,
        backend: str = "qdrant",
        span_collection: str,
        model_id: str,
        dimension: int,
        schema_version: int = 1,
    ) -> dict[str, Any]:
        shared = self.coordinator.ensure_scope_signature(
            user_id,
            collection,
            backend=backend,
            span_collection=span_collection,
            model_id=model_id,
            dimension=dimension,
            schema_version=schema_version,
        )
        self._mirror(shared)
        return shared

    def validate_scope_signature(
        self,
        user_id: str,
        collection: str,
        *,
        backend: str = "qdrant",
        span_collection: str,
        model_id: str,
        dimension: int,
        schema_version: Optional[int] = None,
    ) -> dict[str, Any]:
        return self.coordinator.validate_scope_signature(
            user_id,
            collection,
            backend=backend,
            span_collection=span_collection,
            model_id=model_id,
            dimension=dimension,
            schema_version=schema_version,
        )

    def acquire_scope_lease(
        self,
        user_id: str,
        collection: str,
        owner: str,
        *,
        backend: str = "qdrant",
        lease_seconds: float = 30.0,
    ) -> int:
        token = self.coordinator.acquire_scope_lease(
            user_id,
            collection,
            owner,
            backend=backend,
            lease_seconds=lease_seconds,
        )
        shared = self.coordinator.get_scope_state(
            user_id, collection, backend=backend
        )
        assert shared is not None
        self._mirror(shared)
        return token

    def validate_scope_lease(
        self,
        user_id: str,
        collection: str,
        *,
        owner: str,
        fencing_token: int,
        backend: str = "qdrant",
    ) -> dict[str, Any]:
        return self.coordinator.validate_scope_lease(
            user_id,
            collection,
            owner=owner,
            fencing_token=fencing_token,
            backend=backend,
        )

    def renew_scope_lease(
        self,
        user_id: str,
        collection: str,
        *,
        owner: str,
        fencing_token: int,
        lease_seconds: float = 30.0,
        backend: str = "qdrant",
    ) -> bool:
        renewed = self.coordinator.renew_scope_lease(
            user_id,
            collection,
            owner=owner,
            fencing_token=fencing_token,
            lease_seconds=lease_seconds,
            backend=backend,
        )
        super().renew_scope_lease(
            user_id,
            collection,
            owner=owner,
            fencing_token=fencing_token,
            lease_seconds=lease_seconds,
            backend=backend,
        )
        return renewed

    def release_scope_lease(
        self,
        user_id: str,
        collection: str,
        *,
        owner: str,
        fencing_token: int,
        backend: str = "qdrant",
    ) -> bool:
        released = self.coordinator.release_scope_lease(
            user_id,
            collection,
            owner=owner,
            fencing_token=fencing_token,
            backend=backend,
        )
        shared = self.coordinator.get_scope_state(
            user_id, collection, backend=backend
        )
        if shared is not None:
            self._mirror(shared)
        return released

    def apply_checkpoint(
        self,
        user_id: str,
        collection: str,
        *,
        expected_previous_version: Optional[int],
        new_version: int,
        initialized: bool = True,
        owner: Optional[str] = None,
        fencing_token: Optional[int] = None,
        backend: str = "qdrant",
    ) -> dict[str, Any]:
        shared = self.coordinator.apply_checkpoint(
            user_id,
            collection,
            expected_previous_version=expected_previous_version,
            new_version=new_version,
            initialized=initialized,
            owner=owner,
            fencing_token=fencing_token,
            backend=backend,
        )
        self._mirror(shared)
        local = super().get_scope_state(user_id, collection, backend=backend) or {}
        return {**local, **shared}

    def begin_rebuild_generation(
        self,
        user_id: str,
        collection: str,
        *,
        owner: str,
        fencing_token: int,
        backend: str = "qdrant",
        generation: Optional[int] = None,
    ) -> int:
        shared_generation = self.coordinator.begin_rebuild_generation(
            user_id,
            collection,
            owner=owner,
            fencing_token=fencing_token,
            backend=backend,
        )
        shared = self.coordinator.get_scope_state(
            user_id, collection, backend=backend
        )
        assert shared is not None
        self._mirror(shared)
        if generation is not None and int(generation) != shared_generation:
            raise SpanIndexStateConflict(
                "Explicit local generation conflicts with shared PostgreSQL generation"
            )
        return super().begin_rebuild_generation(
            user_id,
            collection,
            owner=owner,
            fencing_token=fencing_token,
            backend=backend,
            generation=shared_generation,
        )

    def update_rebuild_progress(
        self,
        user_id: str,
        collection: str,
        *,
        owner: str,
        fencing_token: int,
        generation: int,
        cursor: Optional[str],
        processed_docs: int,
        processed_spans: int,
        total_docs: Optional[int] = None,
        lease_seconds: float = 30.0,
        backend: str = "qdrant",
    ) -> dict[str, Any]:
        self.coordinator.renew_scope_lease(
            user_id,
            collection,
            owner=owner,
            fencing_token=fencing_token,
            lease_seconds=lease_seconds,
            backend=backend,
        )
        return super().update_rebuild_progress(
            user_id,
            collection,
            owner=owner,
            fencing_token=fencing_token,
            generation=generation,
            cursor=cursor,
            processed_docs=processed_docs,
            processed_spans=processed_spans,
            total_docs=total_docs,
            lease_seconds=lease_seconds,
            backend=backend,
        )

    def publish_rebuild_generation(
        self,
        user_id: str,
        collection: str,
        *,
        owner: str,
        fencing_token: int,
        generation: int,
        applied_version: int,
        backend: str = "qdrant",
    ) -> dict[str, Any]:
        shared = self.coordinator.publish_rebuild_generation(
            user_id,
            collection,
            owner=owner,
            fencing_token=fencing_token,
            generation=generation,
            applied_version=applied_version,
            backend=backend,
        )
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    UPDATE span_sync_state
                    SET published_generation = ?, applied_version = ?,
                        initialized = 1, lease_owner = NULL, lease_expires_at = NULL,
                        last_error = NULL, last_sync_at = ?, updated_at = ?
                    WHERE user_id = ? AND collection = ? AND backend = ?
                    """,
                    (
                        int(generation),
                        max(0, int(applied_version)),
                        now,
                        now,
                        user_id,
                        collection,
                        backend,
                    ),
                )
                self._conn.execute(
                    """
                    UPDATE span_rebuild_jobs
                    SET status = 'completed', cursor = NULL, updated_at = ?
                    WHERE user_id = ? AND collection = ? AND backend = ?
                    """,
                    (now, user_id, collection, backend),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        self._mirror(shared)
        return shared

    def mark_rebuild_failed(
        self,
        user_id: str,
        collection: str,
        *,
        owner: Optional[str],
        fencing_token: int,
        generation: int,
        error: str,
        backend: str = "qdrant",
    ) -> bool:
        return super().mark_rebuild_failed(
            user_id,
            collection,
            owner=owner,
            fencing_token=fencing_token,
            generation=generation,
            error=error,
            backend=backend,
        )

    def invalidate_scope(
        self,
        user_id: str,
        collection: str,
        *,
        backend: str = "qdrant",
        owner: Optional[str] = None,
        fencing_token: Optional[int] = None,
    ) -> None:
        self.coordinator.invalidate_scope(
            user_id,
            collection,
            backend=backend,
            owner=owner,
            fencing_token=fencing_token,
        )
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    UPDATE span_sync_state
                    SET applied_version = 0, initialized = 0,
                        published_generation = 0, lease_owner = NULL,
                        lease_expires_at = NULL, fencing_token = fencing_token + 1,
                        updated_at = ?
                    WHERE user_id = ? AND collection = ? AND backend = ?
                    """,
                    (now, user_id, collection, backend),
                )
                self._conn.execute(
                    "DELETE FROM span_rebuild_jobs WHERE user_id = ? AND collection = ? "
                    "AND backend = ?",
                    (user_id, collection, backend),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        shared = self.coordinator.get_scope_state(
            user_id, collection, backend=backend
        )
        if shared is not None:
            self._mirror(shared)

    def invalidate_backend(
        self, *, backend: str = "qdrant", span_collection: str
    ) -> int:
        count = self.coordinator.invalidate_backend(
            backend=backend, span_collection=span_collection
        )
        super().invalidate_backend(backend=backend, span_collection=span_collection)
        return count

    def delete_scope_state(
        self, user_id: str, collection: Optional[str] = None
    ) -> int:
        count = self.coordinator.delete_scope_state(user_id, collection)
        super().delete_scope_state(user_id, collection)
        return count
