"""Dual SQLite/PostgreSQL pool abstraction for auth and audit metadata.

The application uses PostgreSQL when ``DB_TYPE=postgres`` and a lightweight
SQLite database (default) for standalone/local deployments. SQLite connections
are wrapped to expose the subset of the asyncpg pool/connection interface used
by :class:`hippocampai.auth.auth_service.AuthService` and audit routes:

- ``pool.acquire()`` async context manager yielding a connection
- ``pool.close()``
- ``conn.fetchrow(query, *args)`` / ``conn.fetch(query, *args)``
- ``conn.execute(query, *args)`` returning an asyncpg-style command tag
- ``conn.transaction()`` async context manager

PostgreSQL remains the authoritative metadata store for distributed/hosted
deployments. SQLite keeps the same logical schema and translates the small set
of PostgreSQL-specific SQL constructs used by the auth/audit code paths.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Optional

logger = logging.getLogger(__name__)

# Match $1, $2, ... positional params (asyncpg style)
_PG_PARAM_RE = re.compile(r"\$(\d+)")
# Match PostgreSQL type casts like ::jsonb, ::text, ::integer
_PG_CAST_RE = re.compile(r"::([A-Za-z_][A-Za-z0-9_]*)")
# Match NOW() + INTERVAL '7 days' / NOW() - INTERVAL '1 hour'
_INTERVAL_EXPR_RE = re.compile(
    r"NOW\(\s*\)\s*([+-])\s*INTERVAL\s*'\s*(\d+)\s+"
    r"(day|days|hour|hours|minute|minutes|second|seconds)\s*'",
    re.IGNORECASE,
)
_NOW_RE = re.compile(r"\bNOW\(\s*\)", re.IGNORECASE)
_CURRENT_DATE_RE = re.compile(r"\bCURRENT_DATE\b", re.IGNORECASE)
_CURRENT_TIMESTAMP_RE = re.compile(r"\bCURRENT_TIMESTAMP\b", re.IGNORECASE)
_ILIKE_RE = re.compile(r"\bILIKE\b", re.IGNORECASE)

_INTERVAL_UNITS = {
    "day": "days",
    "days": "days",
    "hour": "hours",
    "hours": "hours",
    "minute": "minutes",
    "minutes": "minutes",
    "second": "seconds",
    "seconds": "seconds",
}
_SQLITE_NOW_SQL = "strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"
_BOOL_COLUMNS = {
    "is_active",
    "is_admin",
    "email_verified",
    "success",
    "enabled",
    "archive_before_delete",
}
_JSON_COLUMNS = {"metadata", "old_value", "new_value", "details", "scopes"}


def _translate_dialect(sql: str) -> str:
    """Translate PostgreSQL-specific syntax to SQLite where practical."""

    def _interval_replacement(match: re.Match[str]) -> str:
        sign, amount, unit = match.groups()
        modifier = f"{sign}{amount} {_INTERVAL_UNITS[unit.lower()]}"
        return f"strftime('%Y-%m-%dT%H:%M:%fZ', 'now', '{modifier}')"

    # Interval expressions must be translated before the standalone NOW().
    sql = _INTERVAL_EXPR_RE.sub(_interval_replacement, sql)
    sql = _PG_CAST_RE.sub("", sql)
    sql = _CURRENT_DATE_RE.sub("date('now')", sql)
    sql = _CURRENT_TIMESTAMP_RE.sub(_SQLITE_NOW_SQL, sql)
    sql = _NOW_RE.sub(_SQLITE_NOW_SQL, sql)
    sql = _ILIKE_RE.sub("LIKE", sql)
    return sql


def _pg_to_sqlite_sql(sql: str) -> str:
    """Translate PostgreSQL SQL text to SQLite SQL text.

    Kept as a public helper for tests/tools; bound parameter reordering is
    handled separately in :func:`_bind_sqlite_query`.
    """
    return _PG_PARAM_RE.sub("?", _translate_dialect(sql))


def _bind_sqlite_query(sql: str, args: tuple[Any, ...]) -> tuple[str, tuple[Any, ...]]:
    """Translate SQL and bind $N args in occurrence order (including reordered/$N reuse)."""
    translated = _translate_dialect(sql)
    bound: list[Any] = []

    def _replace(match: re.Match[str]) -> str:
        index = int(match.group(1))
        if index < 1 or index > len(args):
            raise ValueError(
                f"SQL placeholder ${index} out of range for {len(args)} bound parameters"
            )
        bound.append(args[index - 1])
        return "?"

    sqlite_sql = _PG_PARAM_RE.sub(_replace, translated)
    if not _PG_PARAM_RE.search(translated) and args:
        raise ValueError("SQL has no $N placeholders but bound parameters were supplied")
    return sqlite_sql, tuple(_sqlite_adapt(value) for value in bound)


def _generate_uuid() -> str:
    """Generate a UUID string for SQLite rows."""
    return str(uuid.uuid4())


def _sqlite_datetime(value: datetime) -> str:
    """Serialize a datetime as UTC ISO text matching SQLite schema defaults."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    return value.strftime("%Y-%m-%dT%H:%M:%S.") + f"{value.microsecond // 1000:03d}Z"


def _sqlite_adapt(value: Any) -> Any:
    """Convert Python types to SQLite-compatible bound values."""
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, datetime):
        return _sqlite_datetime(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return value


def _row_to_dict(cursor_description: Any, row: tuple[Any, ...]) -> dict[str, Any]:
    """Convert a sqlite3 row tuple to a dict with asyncpg-like value types."""
    columns = [desc[0] for desc in cursor_description]
    result = dict(zip(columns, row))
    for column in _BOOL_COLUMNS:
        if column in result and isinstance(result[column], int):
            result[column] = bool(result[column])
    for column in _JSON_COLUMNS:
        value = result.get(column)
        if isinstance(value, str):
            try:
                result[column] = json.loads(value)
            except (ValueError, TypeError):
                # Leave non-JSON legacy text untouched rather than failing auth reads.
                pass
    # asyncpg returns date objects for DATE columns; SQLite returns ISO text.
    date_value = result.get("date")
    if isinstance(date_value, str):
        try:
            result["date"] = date.fromisoformat(date_value)
        except ValueError:
            pass
    return result


class _SQLiteRecord(dict):
    """Dict subclass supporting asyncpg Record-style access."""

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int):
            return list(self.values())[key]
        return super().__getitem__(key)


class _SQLiteConnection:
    """Wrap an aiosqlite connection to expose the asyncpg subset needed by the app."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn
        self._in_transaction = False

    @staticmethod
    def _is_mutation(sql: str) -> bool:
        first = sql.lstrip().split(None, 1)[0].upper() if sql.strip() else ""
        return first in {"INSERT", "UPDATE", "DELETE", "REPLACE"}

    async def fetchrow(self, query: str, *args: Any) -> Optional[_SQLiteRecord]:
        """Fetch one row, supporting SQLite's native RETURNING clause."""
        sql, params = _bind_sqlite_query(query, args)
        if self._conn is None:
            raise RuntimeError("SQLite connection is closed")
        cursor = await self._conn.execute(sql, params)
        row = await cursor.fetchone()
        if row is None or cursor.description is None:
            return None
        return _SQLiteRecord(_row_to_dict(cursor.description, row))

    async def fetch(self, query: str, *args: Any) -> list[_SQLiteRecord]:
        """Fetch multiple rows."""
        sql, params = _bind_sqlite_query(query, args)
        if self._conn is None:
            raise RuntimeError("SQLite connection is closed")
        cursor = await self._conn.execute(sql, params)
        rows = await cursor.fetchall()
        if not rows or cursor.description is None:
            return []
        return [_SQLiteRecord(_row_to_dict(cursor.description, row)) for row in rows]

    async def execute(self, query: str, *args: Any) -> str:
        """Execute a statement and return an asyncpg-style command tag."""
        sql, params = _bind_sqlite_query(query, args)
        if self._conn is None:
            raise RuntimeError("SQLite connection is closed")
        cursor = await self._conn.execute(sql, params)
        rowcount = cursor.rowcount if cursor.rowcount is not None and cursor.rowcount >= 0 else 0
        first = sql.lstrip().split(None, 1)[0].upper() if sql.strip() else ""
        if first == "INSERT":
            return f"INSERT 0 {rowcount}"
        if first == "UPDATE":
            return f"UPDATE {rowcount}"
        if first == "DELETE":
            return f"DELETE {rowcount}"
        return f"OK {rowcount}"

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        """Transaction context manager matching asyncpg's conn.transaction().

        The underlying aiosqlite connection runs in autocommit mode so a
        single mutation statement never leaves a write transaction open across
        an ``await`` that could stall synchronous durable-write connections on
        the event loop; explicit multi-statement transactions issue BEGIN here.
        """
        if self._in_transaction:
            raise RuntimeError("Nested SQLite transactions are not supported by this adapter")
        if self._conn is None:
            raise RuntimeError("SQLite connection is closed")
        await self._conn.execute("BEGIN")
        self._in_transaction = True
        try:
            yield
            await self._conn.commit()
        except Exception:
            await self._conn.rollback()
            raise
        finally:
            self._in_transaction = False


class _SQLitePool:
    """Connection pool-like wrapper around a single serialized aiosqlite connection."""

    def __init__(self, db_path: str) -> None:
        self._db_path = os.path.expanduser(db_path)
        self._conn: Any = None
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        """Open the SQLite database, apply pragmas and initialize the schema."""
        if self._conn is not None:
            return
        import aiosqlite

        if self._db_path != ":memory:":
            db_dir = os.path.dirname(self._db_path)
            if db_dir:
                os.makedirs(db_dir, mode=0o700, exist_ok=True)

        # Autocommit mode: individual mutation statements commit inside the
        # aiosqlite worker thread atomically, avoiding a pending write lock
        # held across the event loop between execute() and commit(). Explicit
        # multi-statement transactions still issue BEGIN/COMMIT in transaction().
        conn = await aiosqlite.connect(self._db_path, isolation_level=None)
        try:
            await conn.execute("PRAGMA journal_mode=WAL")
            await conn.execute("PRAGMA foreign_keys=ON")
            await conn.execute("PRAGMA busy_timeout=5000")

            schema_path = Path(__file__).with_name("schema_sqlite.sql")
            if schema_path.exists():
                await conn.executescript(schema_path.read_text(encoding="utf-8"))
                await conn.commit()
            else:
                logger.warning("SQLite auth schema file not found at %s", schema_path)

            if self._db_path != ":memory:":
                try:
                    os.chmod(self._db_path, 0o600)
                except OSError:
                    logger.debug("Could not restrict permissions on %s", self._db_path)

            self._conn = conn
            logger.info("SQLite database opened at %s", self._db_path)
        except Exception:
            await conn.close()
            raise

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[_SQLiteConnection]:
        """Yield a serialized connection wrapper mimicking asyncpg pool.acquire()."""
        async with self._lock:
            if self._conn is None:
                await self.connect()
            if self._conn is None:
                raise RuntimeError("SQLite pool not connected. Call connect() first.")
            yield _SQLiteConnection(self._conn)

    async def close(self) -> None:
        """Close the database connection."""
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
                self._conn = None
                logger.info("SQLite connection closed")


async def create_db_pool(
    db_type: str = "sqlite",
    # PostgreSQL options
    pg_host: str = "localhost",
    pg_port: int = 5432,
    pg_database: str = "hippocampai",
    pg_user: str = "hippocampai",
    pg_password: str = "",
    pg_min_size: int = 2,
    pg_max_size: int = 10,
    # SQLite options
    sqlite_path: str = "data/hippocampai_auth.db",
) -> Any:
    """Create a database pool for the configured backend.

    Returns either an ``asyncpg.Pool`` or :class:`_SQLitePool`, both exposing
    ``acquire()`` and ``close()`` with asyncpg-compatible connection methods.
    """
    backend = (db_type or "sqlite").strip().lower()
    if backend == "postgres":
        import asyncpg

        pool = await asyncpg.create_pool(
            host=pg_host,
            port=pg_port,
            database=pg_database,
            user=pg_user,
            password=pg_password,
            min_size=pg_min_size,
            max_size=pg_max_size,
        )
        logger.info("PostgreSQL pool created (%s:%s/%s)", pg_host, pg_port, pg_database)
        return pool

    if backend == "sqlite":
        pool = _SQLitePool(sqlite_path)
        await pool.connect()
        return pool

    raise ValueError(f"Unsupported DB_TYPE: {db_type!r}. Use 'sqlite' or 'postgres'.")
