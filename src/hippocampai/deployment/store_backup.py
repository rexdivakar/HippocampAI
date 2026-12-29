"""Coordinated multi-store backup and disaster-recovery restore.

SQLite auth/jobs/derived state and PostgreSQL metadata use the existing
checksummed metadata backup helpers. Qdrant collection snapshots (base and
derived child-span collections) are created, downloaded with authenticated
HTTP streaming and checksummed in the bundle; graph persistence JSON is copied
and checksummed. Redis is excluded explicitly because it is a disposable cache
rebuilt from durable stores.

Consistency is verified with logical watermarks captured before and after all
stores are read (SQLite data_version + logical table statistics, PostgreSQL
logical statistics, Qdrant point counts and graph digest). Any concurrent write
makes the backup fail and clean up rather than publish a torn bundle.

Restore is staged through a persistent journal directory with rollback safety
captures for every touched store. Restores are resumable after failures and
automatically roll back completed live mutations on failure by default. Derived
span collections not present in the backup are explicitly purged and the
derived SQLite span/lexical state is invalidated so stale spans/outbox rows
cannot be resurrected after restore.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import inspect
import json
import logging
import os
import platform
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from hippocampai.consistency.control_store import BARRIER_SCOPE, ControlStore
from hippocampai.deployment.metadata import (
    BackupError,
    RestoreError,
    backup_metadata,
    backup_postgres_metadata,
    restore_metadata,
    restore_postgres_metadata,
)

logger = logging.getLogger(__name__)

BUNDLE_FORMAT = 1
BUNDLE_KIND = "hippocampai-multi-store-backup"
JOURNAL_KIND = "hippocampai-multi-store-restore-journal"
JOURNAL_VERSION = 2
CONSISTENCY_METHOD = "verified_cross_store_state_digest_v3"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha256(data: Any) -> str:
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def _canonical_value(value: Any) -> Any:
    """Canonicalize SQLite/JSON values for deterministic row hashing."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"__bytes__": bytes(value).hex()}
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, dict):
        return {
            str(key): _canonical_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_value(item) for item in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _write_json_atomic(path: Path, payload: Any) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)


def _safe_relative_path(
    root: Path, raw: Any, *, label: str, require_file: bool = True
) -> Path:
    text = str(raw or "")
    if not text or text.startswith("/") or "\\" in text or ".." in Path(text).parts:
        raise RestoreError(f"Unsafe relative path for {label}: {text!r}")
    root_resolved = root.resolve()
    candidate = (root / text).resolve()
    if root_resolved != candidate and root_resolved not in candidate.parents:
        raise RestoreError(f"Path escapes directory for {label}: {text!r}")
    if require_file and not candidate.is_file():
        raise RestoreError(f"Backup file missing for {label}: {candidate}")
    return candidate


def resolve_derived_sqlite_paths(config: Any) -> dict[str, str]:
    """Resolve optional lexical/span-state SQLite paths from config."""
    paths: dict[str, str] = {}
    try:
        from hippocampai.core.contracts import resolve_lexical_db_path

        lexical = resolve_lexical_db_path(config)
        if lexical:
            paths["lexical"] = str(lexical)
    except Exception:  # noqa: BLE001
        pass
    try:
        from hippocampai.hierarchy.span_index import resolve_span_index_state_path

        span_state = resolve_span_index_state_path(config)
        if span_state:
            paths["span_state"] = str(span_state)
    except Exception:  # noqa: BLE001
        pass
    return paths


def _validate_sqlite_backup(path: Path, *, label: str) -> None:
    try:
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise RestoreError(f"SQLite backup unreadable for {label}: {exc}") from exc
    try:
        check = conn.execute("PRAGMA integrity_check").fetchone()
    except sqlite3.Error as exc:
        raise RestoreError(f"SQLite backup unreadable for {label}: {exc}") from exc
    finally:
        conn.close()
    if not check or check[0] != "ok":
        raise RestoreError(f"SQLite backup integrity check failed for {label}: {check}")


def _validate_metadata_manifest(metadata_dir: Path) -> dict[str, Any]:
    manifest_path = metadata_dir / "manifest.json"
    if not manifest_path.is_file():
        raise RestoreError(f"Metadata backup manifest missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RestoreError(f"Invalid metadata backup manifest: {exc}") from exc
    if manifest.get("kind") != "hippocampai-metadata-backup" or manifest.get("format") != 1:
        raise RestoreError("Unsupported metadata backup manifest format")
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries:
        raise RestoreError("Metadata backup manifest has no files")
    for entry in entries:
        filename = str(entry.get("file", ""))
        if not filename or Path(filename).name != filename:
            raise RestoreError(f"Unsafe backup filename in manifest: {filename!r}")
        source = _safe_relative_path(metadata_dir, filename, label=str(entry.get("kind", "file")))
        expected = str(entry.get("sha256", ""))
        actual = _sha256(source)
        if actual != expected:
            raise RestoreError(
                f"Checksum mismatch for metadata {entry.get('kind')} backup: "
                f"expected {expected}, got {actual}"
            )
        if entry.get("kind") != "postgres":
            _validate_sqlite_backup(source, label=str(entry.get("kind", "metadata")))
    return manifest


# ---------------------------------------------------------------------------
# Verified logical watermarks (backup snapshot consistency)
# ---------------------------------------------------------------------------


def _sqlite_logical_state(conn: sqlite3.Connection) -> dict[str, Any]:
    data_version = int(conn.execute("PRAGMA data_version").fetchone()[0])
    names = [
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    ]
    tables: dict[str, dict[str, Any]] = {}
    for name in names:
        escaped = name.replace('"', '""')
        info = conn.execute(f'PRAGMA table_info("{escaped}")').fetchall()
        col_names = [str(row[1]) for row in info]
        if not col_names:
            continue
        cols = set(col_names)
        exprs = ["COUNT(*) AS row_count"]
        timestamp_cols = [
            col
            for col in ("updated_at", "created_at", "deleted_at", "completed_at", "timestamp")
            if col in cols
        ]
        for col in timestamp_cols:
            exprs.append(f'COALESCE(MAX("{col}"), \'\') AS max_{col}')
        if name in {"memory_entity_versions", "memory_tenant_versions"} and "version" in cols:
            exprs.append('COALESCE(SUM("version"), 0) AS sum_version')
        if "seq" in cols:
            exprs.append('COALESCE(MAX("seq"), 0) AS max_seq')
        row = conn.execute(f'SELECT {", ".join(exprs)} FROM "{escaped}"').fetchone()
        entry: dict[str, Any] = {"row_count": int(row[0])}
        for index, col in enumerate(timestamp_cols, start=1):
            entry[f"max_{col}"] = str(row[index]) if row[index] is not None else ""
        cursor = 1 + len(timestamp_cols)
        if name in {"memory_entity_versions", "memory_tenant_versions"} and "version" in cols:
            entry["sum_version"] = int(row[cursor])
            cursor += 1
        if "seq" in cols:
            entry["max_seq"] = int(row[cursor])
        content_rows = []
        for content_row in conn.execute(f'SELECT * FROM "{escaped}"').fetchall():
            content_rows.append(
                json.dumps(
                    [_canonical_value(value) for value in content_row],
                    sort_keys=True,
                    separators=(",", ":"),
                    default=str,
                )
            )
        content_rows.sort()
        entry["content_sha256"] = hashlib.sha256(
            "\n".join(content_rows).encode("utf-8")
        ).hexdigest()
        tables[name] = entry
    encoded = json.dumps(
        {"dialect": "sqlite", "data_version": data_version, "tables": tables},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return {
        "data_version": data_version,
        "tables": tables,
        "state_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def _postgres_logical_state(conn: Any) -> dict[str, Any]:
    cur = conn.cursor()
    tables: dict[str, Any] = {}
    errors: dict[str, str] = {}
    known_tables = (
        "memory_mutations",
        "memory_tombstones",
        "memory_entity_versions",
        "memory_tenant_versions",
        "memory_change_log",
        "lifecycle_state",
    )
    try:
        for table in known_tables:
            try:
                cur.execute("SELECT to_regclass(%s)", (table,))
                row = cur.fetchone()
                if not row or row[0] is None:
                    continue
                try:
                    if table not in {"memory_tombstones", "memory_change_log"}:
                        cur.execute(
                            f"SELECT COUNT(*), COALESCE(MAX(updated_at), '') FROM {table}"
                        )
                    elif table == "memory_tombstones":
                        cur.execute(f"SELECT COUNT(*), COALESCE(MAX(deleted_at), '') FROM {table}")
                    else:
                        cur.execute(f"SELECT COUNT(*), COALESCE(MAX(created_at), '') FROM {table}")
                    count, max_ts = cur.fetchone()
                    tables[table] = {
                        "row_count": int(count),
                        "max_timestamp": str(max_ts or ""),
                    }
                except Exception:  # noqa: BLE001
                    # Older deployments may not have all optional tables/columns.
                    try:
                        cur.execute(f"SELECT COUNT(*) FROM {table}")
                        tables[table] = {"row_count": int(cur.fetchone()[0])}
                    except Exception as fallback_exc:  # noqa: BLE001
                        conn.rollback()
                        errors[table] = f"{type(fallback_exc).__name__}: {fallback_exc}"
            except Exception as table_exc:  # noqa: BLE001
                errors[table] = f"{type(table_exc).__name__}: {table_exc}"
        all_tables: list[str] = []
        try:
            cur.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_type = 'BASE TABLE' "
                "ORDER BY table_name"
            )
            all_tables = [str(item[0]) for item in cur.fetchall() or []]
        except Exception as intro_exc:  # noqa: BLE001
            errors["__introspection__"] = f"{type(intro_exc).__name__}: {intro_exc}"
        for table in sorted(set(tables) | set(all_tables)):
            quoted = table.replace('"', '""')
            try:
                cur.execute(
                    f"SELECT COUNT(*) AS row_count, "
                    f"md5(COALESCE(string_agg(row_to_json(t)::text, E'\\n' "
                    f"ORDER BY row_to_json(t)::text), '')) AS content_sha256 "
                    f'FROM public."{quoted}" AS t'
                )
                digest_row = cur.fetchone()
                digest = str(digest_row[1] or "") if digest_row and len(digest_row) >= 2 else ""
                if digest_row and len(digest_row) >= 2 and len(digest) == 32:
                    tables.setdefault(table, {})["row_count"] = int(digest_row[0])
                    tables[table]["content_sha256"] = digest
                else:
                    errors[table] = "Could not compute PostgreSQL table logical digest"
            except Exception as digest_exc:  # noqa: BLE001
                errors[table] = f"{type(digest_exc).__name__}: {digest_exc}"
                try:
                    conn.rollback()
                except Exception:  # noqa: BLE001
                    pass
    finally:
        try:
            cur.close()
        except Exception:  # noqa: BLE001
            pass
    state: dict[str, Any] = {"tables": tables, "errors": errors}
    state["state_sha256"] = _json_sha256(state)
    return state


class _StoreWatermarkGuard:
    """Capture logical metadata state and verify no commits happened during backup."""

    def __init__(self, config: Any, extra_sqlite: dict[str, str]) -> None:
        self.config = config
        self.db_type = str(getattr(config, "db_type", "sqlite")).lower()
        self.paths: dict[str, Path] = {}
        if self.db_type == "sqlite":
            raw_paths: dict[str, Any] = {
                "auth": getattr(config, "sqlite_path", ""),
                "jobs": getattr(config, "jobs_sqlite_path", None),
            }
            raw_paths.update(extra_sqlite)
            for label, raw in raw_paths.items():
                if raw:
                    self.paths[label] = Path(str(raw)).expanduser()
        self._conns: dict[str, sqlite3.Connection] = {}
        self._pg_conn: Any = None
        self.initial: dict[str, Any] = {}

    def _open_sqlite(self, label: str, path: Path) -> sqlite3.Connection:
        conn = self._conns.get(label)
        if conn is None:
            conn = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
            conn.row_factory = sqlite3.Row
            self._conns[label] = conn
        return conn

    def _capture_sqlite(self, *, open_missing: bool = False) -> dict[str, Any]:
        files: dict[str, Any] = {}
        for label, path in self.paths.items():
            if not path.is_file():
                files[label] = {"exists": False}
                continue
            try:
                conn = self._open_sqlite(label, path)
                files[label] = {"exists": True, **_sqlite_logical_state(conn)}
            except Exception as exc:  # noqa: BLE001
                files[label] = {
                    "exists": True,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        return {"dialect": "sqlite", "files": files}

    def _open_postgres(self) -> Any:
        if self._pg_conn is not None:
            return self._pg_conn
        import psycopg2

        self._pg_conn = psycopg2.connect(
            host=str(getattr(self.config, "postgres_host", "localhost")),
            port=int(getattr(self.config, "postgres_port", 5432)),
            dbname=str(getattr(self.config, "postgres_db", "hippocampai")),
            user=str(getattr(self.config, "postgres_user", "hippocampai")),
            password=str(getattr(self.config, "postgres_password", "")),
            connect_timeout=5,
        )
        self._pg_conn.autocommit = True
        return self._pg_conn

    def _capture_postgres(self) -> dict[str, Any]:
        try:
            conn = self._open_postgres()
            state = _postgres_logical_state(conn)
        except Exception as exc:  # noqa: BLE001
            state = {
                "tables": {},
                "errors": {"__connection__": f"{type(exc).__name__}: {exc}"},
            }
        return {"dialect": "postgres", "state": state}

    def _capture(self) -> dict[str, Any]:
        if self.db_type == "sqlite":
            return self._capture_sqlite(open_missing=True)
        return self._capture_postgres()

    def _capture_strict(self) -> dict[str, Any]:
        state = self._capture()
        errors: list[str] = []
        if self.db_type == "sqlite":
            for label, info in state.get("files", {}).items():
                if isinstance(info, dict) and info.get("error"):
                    errors.append(f"{label}: {info['error']}")
        else:
            pg_state = state.get("state", {})
            raw_errors = pg_state.get("errors") if isinstance(pg_state, dict) else None
            if isinstance(raw_errors, dict):
                errors.extend(f"{table}: {error}" for table, error in raw_errors.items())
            elif raw_errors:
                errors.append(str(raw_errors))
        if errors:
            raise BackupError(
                "Cannot verify live metadata store consistency (failing closed): "
                + "; ".join(errors[:8])
            )
        return state

    def __enter__(self) -> "_StoreWatermarkGuard":
        self.initial = self._capture_strict()
        return self

    def _diff_state(
        self, initial: dict[str, Any], current: dict[str, Any]
    ) -> dict[str, Any]:
        changed: dict[str, Any] = {}
        if self.db_type == "sqlite":
            initial_files = initial.get("files", {})
            current_files = current.get("files", {})
            for label in sorted(set(initial_files) | set(current_files)):
                if initial_files.get(label) != current_files.get(label):
                    changed[label] = {
                        "before": initial_files.get(label, {}).get("data_version")
                        or initial_files.get(label, {}).get("exists"),
                        "after": current_files.get(label, {}).get("data_version")
                        or current_files.get(label, {}).get("exists"),
                    }
        elif initial != current:
            changed = {"postgres": {"before": initial, "after": current}}
        return changed

    def verify_unchanged(self) -> tuple[bool, dict[str, Any]]:
        if self.db_type == "sqlite":
            current = self._capture_sqlite()
        else:
            current = self._capture_postgres()
        changed = self._diff_state(self.initial, current)
        return self.initial == current, changed

    def verify_stage(self, stage: str) -> None:
        """Fail closed if any metadata store changed since backup started."""
        current = self._capture_strict()
        if current != self.initial:
            changed = self._diff_state(self.initial, current)
            raise BackupError(
                f"Live metadata stores changed during backup at stage {stage} "
                f"(logical watermark mismatch: {changed}); quiesce writes or retry"
            )

    def close(self) -> None:
        for conn in self._conns.values():
            try:
                conn.close()
            except sqlite3.Error:
                pass
        self._conns.clear()
        if self._pg_conn is not None:
            try:
                self._pg_conn.close()
            except Exception:  # noqa: BLE001
                pass
            self._pg_conn = None

    def __exit__(self, *args: Any) -> None:
        self.close()


def _derived_span_candidates(
    config: Any, base_collections: Sequence[str]
) -> list[str]:
    """Resolve every derived child-span Qdrant collection name to protect."""
    base = {str(name) for name in base_collections if name}
    candidates: list[str] = []

    def add(name: Any) -> None:
        value = str(name or "").strip()
        if value and value not in base and value not in candidates:
            candidates.append(value)

    explicit = getattr(config, "span_vector_collection", None)
    if explicit:
        add(explicit)
    for collection in list(base) + [
        getattr(config, "collection_facts", None),
        getattr(config, "collection_prefs", None),
    ]:
        if collection:
            add(f"{collection}__span_vectors")
    return candidates


# ---------------------------------------------------------------------------
# Backup stages (wrapped for failure-injection tests)
# ---------------------------------------------------------------------------


def _stage_backup_metadata(
    config: Any,
    metadata_dir: Path,
    *,
    derived: dict[str, str],
    db_type: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if db_type == "sqlite":
        manifest = backup_metadata(
            config.sqlite_path,
            getattr(config, "jobs_sqlite_path", None),
            metadata_dir,
            extra_sqlite=derived,
        )
        entry: dict[str, Any] = {
            "dialect": "sqlite",
            "manifest": "metadata/manifest.json",
            "files": [item["kind"] for item in manifest.get("files", [])],
        }
    else:
        manifest = backup_postgres_metadata(config, metadata_dir)
        entry = {
            "dialect": "postgres",
            "manifest": "metadata/manifest.json",
            "files": [item["kind"] for item in manifest.get("files", [])],
        }
    return manifest, entry


def _qdrant_consistency_state(qdrant_store: Any, collection: str) -> dict[str, Any]:
    """Read and validate a transferable Qdrant logical state digest (fail closed)."""
    method = getattr(qdrant_store, "collection_consistency_state", None)
    if not callable(method):
        raise BackupError(
            f"Cannot verify Qdrant collection {collection!r} consistency: store does not "
            "expose collection_consistency_state; failing closed"
        )
    try:
        raw = method(collection)
    except Exception as exc:  # noqa: BLE001
        raise BackupError(
            f"Cannot verify Qdrant collection {collection!r} consistency: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise BackupError(
            f"Cannot verify Qdrant collection {collection!r} consistency: invalid state"
        )
    digest = str(raw.get("state_sha256") or "")
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest.lower()):
        raise BackupError(
            f"Cannot verify Qdrant collection {collection!r} consistency: "
            "missing/invalid state digest"
        )
    try:
        points = int(raw.get("points", 0))
    except (TypeError, ValueError) as exc:
        raise BackupError(
            f"Cannot verify Qdrant collection {collection!r} consistency: invalid point count"
        ) from exc
    return {
        "exists": bool(raw.get("exists", True)),
        "points": points,
        "state_sha256": digest,
    }


def _stage_backup_qdrant_collection(
    qdrant_store: Any,
    collection: str,
    out: Path,
    *,
    role: str,
    expected_state: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    state_before = _qdrant_consistency_state(qdrant_store, collection)
    if not state_before["exists"]:
        raise BackupError(f"Qdrant collection {collection} does not exist at snapshot start")
    if expected_state is not None and state_before != expected_state:
        raise BackupError(
            f"Qdrant collection {collection} changed before snapshot "
            f"(logical state mismatch: {expected_state} -> {state_before}); "
            "quiesce writes or retry"
        )
    snapshot_name = qdrant_store.create_snapshot(collection)
    if not snapshot_name:
        raise BackupError(f"Qdrant returned no snapshot name for {collection}")
    if hasattr(qdrant_store, "list_snapshots"):
        listed = qdrant_store.list_snapshots(collection)
        if snapshot_name not in listed:
            raise BackupError(
                f"Qdrant snapshot {snapshot_name} for {collection} was not listed"
            )
    destination = out / "qdrant" / collection / snapshot_name
    info = qdrant_store.download_snapshot(collection, snapshot_name, destination)
    if not destination.is_file():
        raise BackupError(f"Qdrant snapshot download did not create {destination}")
    sha = (
        str(info.get("sha256"))
        if isinstance(info, dict) and info.get("sha256")
        else _sha256(destination)
    )
    if _sha256(destination) != sha:
        raise BackupError(
            f"Qdrant snapshot checksum mismatch after download: {destination}"
        )
    state_after = _qdrant_consistency_state(qdrant_store, collection)
    if state_before != state_after:
        raise BackupError(
            f"Qdrant collection {collection} changed during snapshot "
            f"({state_before} -> {state_after}); quiesce writes or retry"
        )
    return {
        "kind": "qdrant_snapshot",
        "role": role,
        "collection": collection,
        "snapshot_name": snapshot_name,
        "file": str(destination.relative_to(out)),
        "sha256": sha,
        "size_bytes": destination.stat().st_size,
        "points_at_backup": state_before["points"],
        "state_sha256": state_before["state_sha256"],
        "state_checked_before": True,
        "state_checked_after": True,
    }


def _stage_backup_graph(raw_graph_path: Any, out: Path) -> Optional[dict[str, Any]]:
    if not raw_graph_path:
        return None
    graph_source = Path(str(raw_graph_path)).expanduser()
    if not graph_source.exists():
        return None
    if not graph_source.is_file():
        raise BackupError(f"Graph persistence path is not a file: {graph_source}")
    before_sha = _sha256(graph_source)
    try:
        json.loads(graph_source.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise BackupError(f"Graph persistence JSON is unreadable: {exc}") from exc
    graph_destination = out / "graph" / "knowledge_graph.json"
    graph_destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(graph_source, graph_destination)
    os.chmod(graph_destination, 0o600)
    dest_sha = _sha256(graph_destination)
    after_sha = _sha256(graph_source)
    if before_sha != dest_sha or before_sha != after_sha:
        raise BackupError(
            "Graph persistence file changed during backup; quiesce writes or retry"
        )
    return {
        "file": str(graph_destination.relative_to(out)),
        "sha256": dest_sha,
        "size_bytes": graph_destination.stat().st_size,
    }


def backup_all_stores(
    config: Any,
    output_dir: str | Path,
    *,
    qdrant_store: Any = None,
    collections: Optional[Sequence[str]] = None,
    extra_sqlite: Optional[dict[str, str]] = None,
    graph_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Create one checksummed, watermark-verified multi-store backup bundle."""
    out = Path(output_dir).expanduser()
    out_existed = out.exists()
    if out.exists() and any(out.iterdir()):
        raise BackupError(f"Backup output directory already exists and is not empty: {out}")
    control_store = ControlStore.for_config(config)
    barrier = control_store.acquire_write_barrier(
        "backup",
        scope=BARRIER_SCOPE,
        metadata={"operation": "backup", "output_dir": str(out.resolve())},
        ttl_seconds=900.0,
    )
    try:
        out.mkdir(parents=True, exist_ok=True)
        db_type = str(getattr(config, "db_type", "sqlite")).lower()
        derived = (
            extra_sqlite
            if extra_sqlite is not None
            else resolve_derived_sqlite_paths(config)
        )
        base_collections = [str(name) for name in (collections or ())]
        derived_candidates = _derived_span_candidates(config, base_collections)
        with _StoreWatermarkGuard(config, derived) as watermark_guard:
            qdrant_records: list[dict[str, Any]] = []
            qdrant_skipped: list[dict[str, Any]] = []
            derived_collections: list[dict[str, Any]] = []
            qdrant_point_counts: dict[str, int] = {}
            initial_qdrant_states: dict[str, dict[str, Any]] = {}
            backed_up_qdrant = set(base_collections) | set(derived_candidates)
            if qdrant_store is not None:
                for collection in list(dict.fromkeys(base_collections + derived_candidates)):
                    initial_qdrant_states[collection] = _qdrant_consistency_state(
                        qdrant_store, collection
                    )
            elif base_collections or derived_candidates:
                raise BackupError(
                    "qdrant_store is required to verify and snapshot requested Qdrant "
                    "collections; failing closed instead of count-only/unverified backup"
                )
            raw_graph_path = (
                graph_path
                if graph_path is not None
                else getattr(config, "graph_persistence_path", None)
            )
            initial_graph_state: dict[str, Any] = {"exists": False, "sha256": None}
            if raw_graph_path:
                graph_source_initial = Path(str(raw_graph_path)).expanduser()
                if graph_source_initial.exists():
                    if not graph_source_initial.is_file():
                        raise BackupError(
                            f"Graph persistence path is not a file: {graph_source_initial}"
                        )
                    initial_graph_state = {
                        "exists": True,
                        "sha256": _sha256(graph_source_initial),
                    }
            metadata_dir = out / "metadata"
            _, metadata_entry = _stage_backup_metadata(
                config, metadata_dir, derived=derived, db_type=db_type
            )
            watermark_guard.verify_stage("after_metadata")
            current_initial_states = {
                collection: _qdrant_consistency_state(qdrant_store, collection)
                for collection in initial_qdrant_states
            }
            for collection, state in current_initial_states.items():
                if state != initial_qdrant_states[collection]:
                    raise BackupError(
                        f"Qdrant collection {collection} changed during metadata backup "
                        f"(logical state mismatch: {initial_qdrant_states[collection]} -> "
                        f"{state}); quiesce writes or retry"
                    )
            if qdrant_store is not None:
                for collection in base_collections:
                    state = initial_qdrant_states[collection]
                    if not state["exists"]:
                        qdrant_skipped.append(
                            {"collection": collection, "reason": "collection_missing"}
                        )
                        continue
                    record = _stage_backup_qdrant_collection(
                        qdrant_store,
                        collection,
                        out,
                        role="primary",
                        expected_state=state,
                    )
                    qdrant_records.append(record)
                    qdrant_point_counts[collection] = int(record["points_at_backup"])
                for collection in derived_candidates:
                    state = initial_qdrant_states[collection]
                    if state["exists"]:
                        record = _stage_backup_qdrant_collection(
                            qdrant_store,
                            collection,
                            out,
                            role="derived_span",
                            expected_state=state,
                        )
                        qdrant_records.append(record)
                        qdrant_point_counts[collection] = int(record["points_at_backup"])
                        derived_collections.append(
                            {
                                "collection": collection,
                                "role": "derived_span",
                                "included_in_backup": True,
                                "status": "included",
                                "restore_action": "upload_snapshot_and_invalidate_state",
                            }
                        )
                    else:
                        derived_collections.append(
                            {
                                "collection": collection,
                                "role": "derived_span",
                                "included_in_backup": False,
                                "status": "not_present_at_backup",
                                "restore_action": "purge_if_present_and_rebuild",
                            }
                        )
                watermark_guard.verify_stage("after_qdrant")
            else:
                for collection in derived_candidates:
                    derived_collections.append(
                        {
                            "collection": collection,
                            "role": "derived_span",
                            "included_in_backup": False,
                            "status": "not_checked_no_qdrant_store",
                            "restore_action": "purge_if_present_and_rebuild",
                        }
                    )

            graph_record = _stage_backup_graph(raw_graph_path, out)
            watermark_guard.verify_stage("after_graph")
            if raw_graph_path:
                graph_source = Path(str(raw_graph_path)).expanduser()
                current_graph_state = {
                    "exists": graph_source.is_file(),
                    "sha256": _sha256(graph_source) if graph_source.is_file() else None,
                }
                if current_graph_state != initial_graph_state or (
                    graph_record is not None
                    and graph_record.get("sha256") != initial_graph_state["sha256"]
                ) or (graph_record is None and initial_graph_state.get("exists")):
                    raise BackupError(
                        "Graph persistence file changed during backup "
                        "(logical state mismatch); quiesce writes or retry"
                    )
            for collection, initial_state in initial_qdrant_states.items():
                final_state = _qdrant_consistency_state(qdrant_store, collection)
                if final_state != initial_state:
                    raise BackupError(
                        f"Qdrant collection {collection} changed during backup "
                        f"(logical state mismatch: {initial_state} -> {final_state}); "
                        "quiesce writes or retry"
                    )
            qdrant_state_digest = _json_sha256(initial_qdrant_states)
            consistency = {
                "method": CONSISTENCY_METHOD,
                "write_coordination": "validated_durable_mutation_sequences",
                "digest_algorithm": "sha256_bounded_streaming_commutative_v3",
                "quiescent": True,
                "write_barrier": {
                    "scope": BARRIER_SCOPE,
                    "reason": "backup",
                    "enforced": True,
                },
                "metadata_watermark": watermark_guard.initial,
                "metadata_watermark_sha256": _json_sha256(watermark_guard.initial),
                "qdrant_collection_states": initial_qdrant_states,
                "qdrant_state_sha256": qdrant_state_digest,
                "qdrant_point_counts": qdrant_point_counts,
                "qdrant_collections_checked": sorted(backed_up_qdrant)
                if qdrant_store is not None
                else [],
                "graph_sha256": graph_record.get("sha256") if graph_record else None,
                "stage_boundaries_verified": [
                    "after_metadata",
                    "after_qdrant",
                    "after_graph",
                    "final_qdrant_states",
                ],
                "stores_verified": [
                    "metadata",
                    *(["qdrant"] if qdrant_store is not None else []),
                    *(["graph"] if graph_record is not None else []),
                ],
            }

        ledger_entries = control_store.list_deletions()
        ledger_path = out / "deletion_ledger.json"
        _write_json_atomic(
            ledger_path,
            {
                "schema_version": 1,
                "scope": "independent_durable_deletion_ledger",
                "entries": ledger_entries,
            },
        )
        ledger_entry = {
            "file": "deletion_ledger.json",
            "sha256": _sha256(ledger_path),
            "entries": len(ledger_entries),
            "scope": "independent_durable_deletion_ledger",
        }
        manifest = {
            "format": BUNDLE_FORMAT,
            "kind": BUNDLE_KIND,
            "created_at": _iso(_utcnow()),
            "metadata": metadata_entry,
            "deletion_ledger": ledger_entry,
            "qdrant": qdrant_records,
            "qdrant_skipped": qdrant_skipped,
            "derived_collections": derived_collections,
            "derived_state": {
                "span_vectors": {
                    "enabled": bool(getattr(config, "enable_span_vectors", False)),
                    "collections": [item["collection"] for item in derived_collections],
                    "rebuild_required_after_restore": True,
                },
                "lexical_state": "invalidated_after_restore",
                "span_outbox": "cleared_after_restore",
            },
            "consistency": consistency,
            "graph": graph_record,
            "excluded": [
                {
                    "store": "redis",
                    "reason": "disposable cache; rebuilds from Qdrant vectors and metadata",
                }
            ],
            "restore_notes": [
                "Backup checksums and cross-store logical state digests are verified before publishing.",
                "Restore stages all work with a destination-bound persistent journal and rollback safety copies.",
                "Every destructive multi-store restore requires explicit force authorization (--force).",
                "Derived span collections are included when present; otherwise purged and rebuilt.",
            ],
        }
        manifest_path = out / "manifest.json"
        _write_json_atomic(manifest_path, manifest)
        return {**manifest, "backup_dir": str(out), "manifest": str(manifest_path)}
    except Exception:
        shutil.rmtree(out, ignore_errors=True)
        if out_existed:
            out.mkdir(parents=True, exist_ok=True)
        raise
    finally:
        try:
            control_store.release_write_barrier(barrier["barrier_id"], barrier["owner"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to release backup write barrier: %s", type(exc).__name__)


# ---------------------------------------------------------------------------
# Staged restore journal, rollback capture and restore stages
# ---------------------------------------------------------------------------


def _default_staging_dir(backup: Path) -> Path:
    return backup.parent / f".{backup.name}.restore-staging"


def _journal_path(staging_dir: Path) -> Path:
    return staging_dir / "restore_journal.json"


def _read_journal(staging_dir: Path) -> Optional[dict[str, Any]]:
    path = _journal_path(staging_dir)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise RestoreError(f"Invalid restore journal {path}: {exc}") from exc
    if data.get("kind") != JOURNAL_KIND or data.get("version") != JOURNAL_VERSION:
        raise RestoreError(f"Unsupported restore journal format in {path}")
    return data


def _set_stage(
    journal: dict[str, Any],
    staging_dir: Path,
    name: str,
    status: str,
    *,
    error: Optional[str] = None,
) -> None:
    stages = journal.setdefault("stages", [])
    entry = next((item for item in stages if item.get("name") == name), None)
    if entry is None:
        entry = {"name": name, "status": "pending", "error": None}
        stages.append(entry)
    entry["status"] = status
    if error is not None:
        entry["error"] = error
    journal["updated_at"] = _iso(_utcnow())
    _write_json_atomic(_journal_path(staging_dir), journal)


def _stage_status(journal: dict[str, Any], name: str) -> str:
    for item in journal.get("stages", []):
        if item.get("name") == name:
            return str(item.get("status") or "pending")
    return "pending"


def _metadata_targets(
    config: Any,
    *,
    extra_sqlite: Optional[dict[str, str]],
    auth_path: Optional[str | Path],
    jobs_path: Optional[str | Path],
) -> dict[str, str]:
    targets: dict[str, str] = {}
    auth = auth_path if auth_path is not None else getattr(config, "sqlite_path", None)
    if auth:
        targets["auth"] = str(auth)
    jobs = jobs_path if jobs_path is not None else getattr(config, "jobs_sqlite_path", None)
    if jobs:
        targets["jobs"] = str(jobs)
    derived = (
        extra_sqlite if extra_sqlite is not None else resolve_derived_sqlite_paths(config)
    )
    for kind, raw in derived.items():
        if raw:
            targets[kind] = str(raw)
    return targets


def _canonical_path(raw: Any) -> str:
    return str(Path(str(raw)).expanduser().resolve())


def _database_destination_identity(config: Any, db_type: str) -> dict[str, Any]:
    if db_type == "sqlite":
        return {"dialect": "sqlite"}
    try:
        import psycopg2

        conn = psycopg2.connect(
            host=str(getattr(config, "postgres_host", "localhost")),
            port=int(getattr(config, "postgres_port", 5432)),
            dbname=str(getattr(config, "postgres_db", "hippocampai")),
            user=str(getattr(config, "postgres_user", "hippocampai")),
            password=str(getattr(config, "postgres_password", "")),
            connect_timeout=5,
        )
    except Exception as exc:  # noqa: BLE001
        raise RestoreError(
            "Cannot verify PostgreSQL destination database identity: "
            f"{type(exc).__name__}"
        ) from exc
    try:
        conn.autocommit = True
        cur = conn.cursor()
        try:
            cur.execute(
                "SELECT oid, current_database() FROM pg_database "
                "WHERE datname = current_database()"
            )
            row = cur.fetchone()
        finally:
            cur.close()
        if not row:
            raise RestoreError("Cannot resolve PostgreSQL destination database identity")
        return {
            "dialect": "postgres",
            "host": str(getattr(config, "postgres_host", "localhost")),
            "port": int(getattr(config, "postgres_port", 5432)),
            "dbname": str(row[1]),
            "user": str(getattr(config, "postgres_user", "hippocampai")),
            "database_oid": int(row[0]),
        }
    except RestoreError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise RestoreError(
            "Cannot resolve PostgreSQL destination database identity: "
            f"{type(exc).__name__}"
        ) from exc
    finally:
        conn.close()


def _qdrant_destination_identity(
    qdrant_store: Any, config: Any, collections: Sequence[str]
) -> dict[str, Any]:
    endpoint = None
    if qdrant_store is not None:
        endpoint = getattr(qdrant_store, "_url", None) or getattr(
            qdrant_store, "url", None
        )
    if not endpoint:
        endpoint = getattr(config, "qdrant_url", None)
    if not endpoint:
        endpoint = "unconfigured"
    return {
        "endpoint": str(endpoint).rstrip("/"),
        "collections": sorted({str(name) for name in collections if name}),
    }


def _destination_binding(
    config: Any,
    qdrant_store: Any,
    *,
    db_type: str,
    metadata_targets: dict[str, str],
    graph_target: Any,
    collections: Sequence[str],
) -> dict[str, Any]:
    binding: dict[str, Any] = {
        "schema_version": 1,
        "db_type": db_type,
        "database": _database_destination_identity(config, db_type),
        "infrastructure": {
            "platform": platform.system().lower(),
            "machine": platform.machine().lower(),
            "python_major_minor": f"{platform.python_version_tuple()[0]}.{platform.python_version_tuple()[1]}",
        },
        "metadata_targets": {
            kind: _canonical_path(path)
            for kind, path in sorted(metadata_targets.items())
        },
        "graph_target": _canonical_path(graph_target) if graph_target else None,
        "qdrant": _qdrant_destination_identity(qdrant_store, config, collections),
    }
    binding["sha256"] = _json_sha256(binding)
    return binding


def _validate_rollback_destination(
    journal: dict[str, Any],
    *,
    config: Any,
    qdrant_store: Any,
) -> dict[str, Any]:
    stored = journal.get("destination_binding")
    if not isinstance(stored, dict):
        raise RestoreError("Restore journal is missing destination binding; failing closed")
    body = {key: value for key, value in stored.items() if key != "sha256"}
    if _json_sha256(body) != str(stored.get("sha256", "")):
        raise RestoreError("Restore journal destination binding checksum mismatch")
    if config is None:
        raise RestoreError(
            "Rollback destination validation requires config to verify bound infrastructure"
        )
    db_type = str(stored.get("db_type", ""))
    configured_db_type = str(getattr(config, "db_type", "sqlite")).lower()
    if configured_db_type != db_type:
        raise RestoreError(
            f"Rollback destination dialect mismatch: journal={db_type!r} "
            f"configured={configured_db_type!r}"
        )
    if db_type == "postgres":
        current_identity = _database_destination_identity(config, db_type)
        if current_identity != stored.get("database"):
            raise RestoreError("Rollback PostgreSQL destination database identity mismatch")
    targets = stored.get("metadata_targets") or {}
    if db_type == "sqlite":
        for kind, attr in (("auth", "sqlite_path"), ("jobs", "jobs_sqlite_path")):
            if kind in targets and getattr(config, attr, None):
                if _canonical_path(getattr(config, attr)) != targets[kind]:
                    raise RestoreError(
                        f"Rollback SQLite destination path mismatch for {kind}"
                    )
    graph_target = stored.get("graph_target")
    configured_graph = getattr(config, "graph_persistence_path", None)
    if graph_target and configured_graph:
        if _canonical_path(configured_graph) != graph_target:
            raise RestoreError("Rollback graph destination path mismatch")
    qdrant_bound = stored.get("qdrant") or {}
    capture = journal.get("rollback") or {}
    captured_collections = sorted(
        str(name)
        for name in (capture.get("qdrant") or {}).keys()
        if name
    )
    if captured_collections:
        if qdrant_store is None:
            raise RestoreError("Rollback requires bound qdrant_store destination")
        allowed = set(qdrant_bound.get("collections") or [])
        if not set(captured_collections) <= allowed:
            raise RestoreError(
                "Rollback Qdrant collections are not bound to this destination: "
                f"{sorted(set(captured_collections) - allowed)}"
            )
        current_qdrant = _qdrant_destination_identity(
            qdrant_store, config, sorted(str(name) for name in allowed)
        )
        if current_qdrant.get("endpoint") != qdrant_bound.get("endpoint"):
            raise RestoreError("Rollback Qdrant destination endpoint mismatch")
    if db_type == "sqlite":
        metadata_capture = capture.get("metadata") or {}
        for kind, info in metadata_capture.items():
            if not isinstance(info, dict) or not info.get("path"):
                continue
            bound_target = targets.get(kind)
            if bound_target and _canonical_path(info["path"]) != bound_target:
                raise RestoreError(
                    f"Rollback capture path for {kind} does not match destination binding"
                )
    if capture.get("graph", {}).get("path") and graph_target:
        if _canonical_path(capture["graph"]["path"]) != graph_target:
            raise RestoreError("Rollback capture graph path does not match destination binding")
    return stored


def _sqlite_online_copy(source: Path, destination: Path) -> str:
    if not source.is_file():
        raise RestoreError(f"Live SQLite file missing during rollback capture: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        src = sqlite3.connect(str(source), timeout=5.0)
    except sqlite3.Error as exc:
        raise RestoreError(f"Live SQLite open failed during rollback capture: {source}: {exc}") from exc
    try:
        try:
            check = src.execute("PRAGMA integrity_check").fetchone()
        except sqlite3.Error as exc:
            raise RestoreError(
                f"Live SQLite unreadable during rollback capture for {source}: {exc}"
            ) from exc
        if not check or check[0] != "ok":
            raise RestoreError(f"Live SQLite integrity check failed for {source}: {check}")
        dest = sqlite3.connect(str(destination))
        try:
            src.backup(dest)
            dest.commit()
        except sqlite3.Error as exc:
            raise RestoreError(
                f"Live SQLite copy failed during rollback capture for {source}: {exc}"
            ) from exc
        finally:
            dest.close()
    finally:
        src.close()
    os.chmod(destination, 0o600)
    return _sha256(destination)


def _stage_capture_rollback(
    staging_dir: Path,
    config: Any,
    *,
    qdrant_store: Any,
    touched_collections: list[str],
    metadata_targets: dict[str, str],
    raw_graph_target: Any,
    db_type: str,
) -> dict[str, Any]:
    rollback_root = staging_dir / "rollback"
    shutil.rmtree(rollback_root, ignore_errors=True)
    rollback_root.mkdir(parents=True, exist_ok=True)
    capture: dict[str, Any] = {"qdrant": {}, "metadata": {}, "graph": {}}

    for collection in touched_collections:
        state_before = _qdrant_consistency_state(qdrant_store, collection)
        if not state_before["exists"]:
            capture["qdrant"][collection] = {
                "existed": False,
                "state_sha256": state_before["state_sha256"],
            }
            continue
        snapshot_name = qdrant_store.create_snapshot(collection)
        if not snapshot_name:
            raise RestoreError(
                f"Rollback safety snapshot creation returned no name for {collection}"
            )
        destination = rollback_root / "qdrant" / collection / snapshot_name
        info = qdrant_store.download_snapshot(collection, snapshot_name, destination)
        if not destination.is_file():
            raise RestoreError(
                f"Rollback safety snapshot download failed for {collection}"
            )
        sha = str(info.get("sha256")) if isinstance(info, dict) and info.get("sha256") else _sha256(destination)
        if _sha256(destination) != sha:
            raise RestoreError(
                f"Rollback safety snapshot checksum mismatch for {collection}"
            )
        state_after = _qdrant_consistency_state(qdrant_store, collection)
        if state_before != state_after:
            raise RestoreError(
                f"Rollback safety snapshot for {collection} was inconsistent "
                f"({state_before} -> {state_after})"
            )
        capture["qdrant"][collection] = {
            "existed": True,
            "points": state_before["points"],
            "state_sha256": state_before["state_sha256"],
            "snapshot_name": snapshot_name,
            "file": str(destination.relative_to(staging_dir)),
            "sha256": sha,
        }

    if db_type == "sqlite":
        for kind, raw in metadata_targets.items():
            target = Path(raw).expanduser()
            if target.is_file():
                staged = rollback_root / "metadata" / f"{kind}.db"
                sha = _sqlite_online_copy(target, staged)
                capture["metadata"][kind] = {
                    "existed": True,
                    "path": str(target),
                    "file": str(staged.relative_to(staging_dir)),
                    "sha256": sha,
                }
            else:
                capture["metadata"][kind] = {"existed": False, "path": str(target)}
    else:
        postgres_dir = rollback_root / "metadata"
        backup_postgres_metadata(config, postgres_dir)
        capture["metadata"] = {
            "dialect": "postgres",
            "file": str(postgres_dir.relative_to(staging_dir)),
        }

    graph_capture: dict[str, Any] = {"existed": False}
    if raw_graph_target:
        target = Path(str(raw_graph_target)).expanduser()
        graph_capture["path"] = str(target)
        if target.is_file():
            staged = rollback_root / "graph" / "knowledge_graph.json"
            staged.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, staged)
            os.chmod(staged, 0o600)
            graph_capture = {
                "existed": True,
                "path": str(target),
                "file": str(staged.relative_to(staging_dir)),
                "sha256": _sha256(staged),
            }
    capture["graph"] = graph_capture
    capture["captured_at"] = _iso(_utcnow())
    return capture


def _stage_purge_derived_collection(qdrant_store: Any, collection: str) -> dict[str, Any]:
    exists = bool(
        not hasattr(qdrant_store, "collection_exists")
        or qdrant_store.collection_exists(collection)
    )
    if not exists:
        return {"collection": collection, "existed": False, "purged": False}
    if not hasattr(qdrant_store, "delete_collection"):
        raise RestoreError(
            f"Qdrant store cannot delete stale derived span collection {collection}"
        )
    deleted = bool(qdrant_store.delete_collection(collection))
    if not deleted:
        raise RestoreError(f"Failed to purge derived span collection {collection}")
    if hasattr(qdrant_store, "collection_exists") and qdrant_store.collection_exists(collection):
        raise RestoreError(f"Derived span collection {collection} still exists after purge")
    return {"collection": collection, "existed": True, "purged": True}


def _stage_restore_qdrant_collection(
    qdrant_store: Any, record: dict[str, Any], source: Path
) -> dict[str, Any]:
    collection = str(record["collection"])
    expected_sha = str(record.get("sha256", ""))
    expected_state_sha = str(record.get("state_sha256", ""))
    if not expected_state_sha:
        raise RestoreError(
            f"Qdrant backup record for {collection} lacks verified state digest; "
            "failing closed"
        )
    if _sha256(source) != expected_sha:
        raise RestoreError(f"Checksum mismatch for qdrant snapshot {source.name}")
    if not qdrant_store.upload_snapshot(collection, source):
        raise RestoreError(f"Qdrant snapshot upload failed for {collection}")
    expected_points = record.get("points_at_backup")
    restored_state = _qdrant_consistency_state(qdrant_store, collection)
    if not restored_state["exists"]:
        raise RestoreError(f"Restored Qdrant collection {collection} is missing")
    if expected_points is not None and restored_state["points"] != int(expected_points):
        raise RestoreError(
            f"Restored Qdrant collection {collection} has {restored_state['points']} points, "
            f"expected {expected_points}"
        )
    if restored_state["state_sha256"] != expected_state_sha:
        raise RestoreError(
            f"Restored Qdrant collection {collection} logical state digest mismatch; "
            "snapshot is corrupt or inconsistent"
        )
    return {
        "collection": collection,
        "role": record.get("role", "primary"),
        "snapshot_name": record.get("snapshot_name"),
        "sha256": expected_sha,
        "state_sha256": expected_state_sha,
        "points": restored_state["points"],
    }


def _stage_restore_metadata(
    metadata_dir: Path,
    config: Any,
    *,
    db_type: str,
    auth_path: Optional[str | Path],
    jobs_path: Optional[str | Path],
    extra_sqlite: Optional[dict[str, str]],
) -> dict[str, Any]:
    if db_type == "sqlite":
        derived = (
            extra_sqlite if extra_sqlite is not None else resolve_derived_sqlite_paths(config)
        )
        return restore_metadata(
            metadata_dir,
            auth_path or config.sqlite_path,
            jobs_path if jobs_path is not None else getattr(config, "jobs_sqlite_path", None),
            force=True,
            extra_sqlite=derived,
        )
    return restore_postgres_metadata(metadata_dir, config, force=True)


def _stage_restore_graph(graph_source: Path, target: Path) -> dict[str, Any]:
    target.parent.mkdir(parents=True, exist_ok=True)
    pre_restore: Optional[str] = None
    if target.exists():
        stamp = _utcnow().strftime("%Y%m%dT%H%M%SZ")
        safety = target.with_name(f"{target.name}.pre-restore-{stamp}")
        shutil.copy2(target, safety)
        os.chmod(safety, 0o600)
        pre_restore = str(safety)
    temp = target.with_name(f".{target.name}.restore.tmp")
    shutil.copy2(graph_source, temp)
    os.chmod(temp, 0o600)
    os.replace(temp, target)
    return {"restored": str(target), "sha256": _sha256(target), "pre_restore_backup": pre_restore}


def _restore_raw_sqlite_file(source: Path, target: Path, existed: bool) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not existed:
        for suffix in ("", "-wal", "-shm"):
            Path(str(target) + suffix).unlink(missing_ok=True)
        return
    temp = target.with_name(f".{target.name}.rollback.tmp")
    shutil.copy2(source, temp)
    os.chmod(temp, 0o600)
    for suffix in ("-wal", "-shm"):
        Path(str(target) + suffix).unlink(missing_ok=True)
    os.replace(temp, target)
    check = sqlite3.connect(f"{target.resolve().as_uri()}?mode=ro", uri=True)
    try:
        integrity = check.execute("PRAGMA integrity_check").fetchone()
    finally:
        check.close()
    if not integrity or integrity[0] != "ok":
        raise RestoreError(f"Rollback SQLite integrity check failed for {target}: {integrity}")


def _validate_rollback_capture(journal: dict[str, Any], staging_dir: Path) -> None:
    capture = journal.get("rollback")
    if not isinstance(capture, dict):
        raise RestoreError("Restore journal has no rollback capture to apply")
    qdrant_capture = capture.get("qdrant") or {}
    if not isinstance(qdrant_capture, dict):
        raise RestoreError("Invalid rollback Qdrant capture")
    for collection, info in qdrant_capture.items():
        if not isinstance(info, dict):
            raise RestoreError(f"Invalid rollback capture entry for collection {collection!r}")
        if info.get("existed"):
            source = _safe_relative_path(
                staging_dir, info.get("file"), label=f"rollback snapshot {collection}"
            )
            if _sha256(source) != str(info.get("sha256", "")):
                raise RestoreError(f"Rollback snapshot checksum mismatch for {collection}")
            if not str(info.get("state_sha256", "")):
                raise RestoreError(
                    f"Rollback capture for {collection} lacks verified state digest"
                )
    metadata_capture = capture.get("metadata") or {}
    if not isinstance(metadata_capture, dict):
        raise RestoreError("Invalid rollback metadata capture")
    if metadata_capture.get("dialect") == "postgres":
        pg_dir = _safe_relative_path(
            staging_dir,
            metadata_capture.get("file"),
            label="postgres rollback directory",
            require_file=False,
        )
        if not pg_dir.is_dir():
            raise RestoreError(f"PostgreSQL rollback backup directory missing: {pg_dir}")
        _validate_metadata_manifest(pg_dir)
    else:
        for kind, info in metadata_capture.items():
            if not isinstance(info, dict):
                raise RestoreError(f"Invalid rollback metadata capture for {kind!r}")
            if info.get("existed"):
                source = _safe_relative_path(
                    staging_dir, info.get("file"), label=f"rollback metadata {kind}"
                )
                if _sha256(source) != str(info.get("sha256", "")):
                    raise RestoreError(
                        f"Rollback metadata checksum mismatch for {kind}"
                    )
                _validate_sqlite_backup(source, label=f"rollback {kind}")
                if not info.get("path"):
                    raise RestoreError(
                        f"Rollback metadata capture for {kind} lacks destination path"
                    )
    graph_capture = capture.get("graph") or {}
    if not isinstance(graph_capture, dict):
        raise RestoreError("Invalid rollback graph capture")
    if graph_capture.get("existed"):
        source = _safe_relative_path(
            staging_dir, graph_capture.get("file"), label="rollback graph"
        )
        if _sha256(source) != str(graph_capture.get("sha256", "")):
            raise RestoreError("Rollback graph checksum mismatch")
        try:
            json.loads(source.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise RestoreError(f"Rollback graph JSON is invalid: {exc}") from exc


def _perform_rollback(
    staging_dir: Path,
    journal: dict[str, Any],
    *,
    qdrant_store: Any = None,
    config: Any = None,
) -> dict[str, Any]:
    capture = journal.get("rollback")
    if not isinstance(capture, dict):
        raise RestoreError("Restore journal has no rollback capture to apply")
    restored_qdrant: list[dict[str, Any]] = []
    qdrant_capture = capture.get("qdrant", {})
    if qdrant_capture and qdrant_store is None:
        raise RestoreError("Rollback requires qdrant_store to restore captured collections")
    for collection, info in qdrant_capture.items():
        if info.get("existed"):
            source = _safe_relative_path(
                staging_dir, info.get("file"), label=f"rollback snapshot {collection}"
            )
            if _sha256(source) != str(info.get("sha256", "")):
                raise RestoreError(f"Rollback snapshot checksum mismatch for {collection}")
            expected_state_sha = str(info.get("state_sha256", ""))
            if not expected_state_sha:
                raise RestoreError(
                    f"Rollback capture for {collection} lacks verified state digest; "
                    "failing closed"
                )
            if not qdrant_store.upload_snapshot(collection, source):
                raise RestoreError(f"Rollback Qdrant upload failed for {collection}")
            rolled_state = _qdrant_consistency_state(qdrant_store, collection)
            if not rolled_state["exists"]:
                raise RestoreError(f"Rollback Qdrant collection {collection} is missing")
            expected_points = info.get("points")
            if expected_points is not None and rolled_state["points"] != int(expected_points):
                raise RestoreError(
                    f"Rollback Qdrant count mismatch for {collection}: "
                    f"{rolled_state['points']} != {int(expected_points)}"
                )
            if rolled_state["state_sha256"] != expected_state_sha:
                raise RestoreError(
                    f"Rollback Qdrant logical state mismatch for {collection}"
                )
            restored_qdrant.append({"collection": collection, "restored": True})
        else:
            state = _qdrant_consistency_state(qdrant_store, collection)
            exists = bool(state.get("exists"))
            if exists:
                if not hasattr(qdrant_store, "delete_collection"):
                    raise RestoreError(
                        f"Cannot remove rollback collection {collection}: no delete_collection"
                    )
                qdrant_store.delete_collection(collection)
            after_state = _qdrant_consistency_state(qdrant_store, collection)
            if after_state.get("exists"):
                raise RestoreError(
                    f"Rollback collection {collection} still exists after removal"
                )
            restored_qdrant.append({"collection": collection, "removed": True})

    metadata_capture = capture.get("metadata", {})
    metadata_result: dict[str, Any]
    if metadata_capture.get("dialect") == "postgres":
        if config is None:
            raise RestoreError("PostgreSQL rollback requires config")
        postgres_dir = _safe_relative_path(
            staging_dir, metadata_capture.get("file"), label="postgres rollback directory",
            require_file=False,
        )
        metadata_result = restore_postgres_metadata(postgres_dir, config, force=True)
    else:
        for kind, info in metadata_capture.items():
            target = Path(str(info.get("path"))).expanduser()
            if info.get("existed"):
                source = _safe_relative_path(
                    staging_dir, info.get("file"), label=f"rollback metadata {kind}"
                )
                if _sha256(source) != str(info.get("sha256", "")):
                    raise RestoreError(
                        f"Rollback metadata checksum mismatch for {kind}"
                    )
                _restore_raw_sqlite_file(source, target, True)
            else:
                _restore_raw_sqlite_file(target, target, False)
        metadata_result = {"rolled_back": True, "kinds": sorted(metadata_capture)}

    graph_capture = capture.get("graph", {})
    graph_result: dict[str, Any] = {"restored": False}
    if graph_capture.get("path"):
        target = Path(str(graph_capture["path"])).expanduser()
        if graph_capture.get("existed"):
            source = _safe_relative_path(
                staging_dir, graph_capture.get("file"), label="rollback graph"
            )
            if _sha256(source) != str(graph_capture.get("sha256", "")):
                raise RestoreError("Rollback graph checksum mismatch")
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name(f".{target.name}.rollback.tmp")
            shutil.copy2(source, temp)
            os.chmod(temp, 0o600)
            os.replace(temp, target)
            graph_result = {"restored": True, "path": str(target)}
        else:
            target.unlink(missing_ok=True)
            graph_result = {"removed": True, "path": str(target)}
    cache_generation: Optional[int] = None
    if config is not None:
        try:
            cache_generation = ControlStore.for_config(config).bump_cache_generation("query")
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not bump durable cache generation after rollback: %s",
                type(exc).__name__,
            )
    return {
        "qdrant": restored_qdrant,
        "metadata": metadata_result,
        "graph": graph_result,
        "cache_generation": cache_generation,
        "rolled_back_at": _iso(_utcnow()),
    }


def rollback_restore_staging(
    staging_dir: str | Path,
    *,
    qdrant_store: Any = None,
    config: Any = None,
    force: bool = False,
    cache_store: Any = None,
    cache_invalidator: Optional[Callable[[], Any]] = None,
) -> dict[str, Any]:
    """Explicitly roll back a staged restore using persisted, destination-bound captures."""
    staging = Path(staging_dir).expanduser()
    journal = _read_journal(staging)
    if journal is None:
        raise RestoreError(f"Restore journal not found in {staging}")
    if not force:
        raise RestoreError(
            "Rolling back durable stores is destructive and requires explicit force "
            "authorization; pass force=True (CLI: --force)"
        )
    _validate_rollback_destination(journal, config=config, qdrant_store=qdrant_store)
    _validate_rollback_capture(journal, staging)
    cache_result = _invalidate_restored_runtime_caches(
        qdrant_store, cache_store=cache_store, cache_invalidator=cache_invalidator
    )
    if journal.get("status") == "rolled_back":
        cached = dict(journal.get("rollback_result") or {"status": "rolled_back"})
        cached["cache_invalidation"] = cache_result
        return cached
    result = _perform_rollback(staging, journal, qdrant_store=qdrant_store, config=config)
    result["cache_invalidation"] = cache_result
    journal["status"] = "rolled_back"
    journal["rollback_result"] = result
    journal["updated_at"] = _iso(_utcnow())
    _write_json_atomic(_journal_path(staging), journal)
    return result


def _preflight_restore(
    backup: Path,
    config: Any,
    *,
    qdrant_store: Any,
    force: bool,
    extra_sqlite: Optional[dict[str, str]],
    auth_path: Optional[str | Path],
    jobs_path: Optional[str | Path],
    graph_path: Optional[str | Path],
    skip_existing_guard: bool,
) -> dict[str, Any]:
    manifest_path = backup / "manifest.json"
    if not manifest_path.is_file():
        raise RestoreError(f"Multi-store backup manifest missing: {manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RestoreError(f"Invalid multi-store backup manifest: {exc}") from exc
    if manifest.get("kind") != BUNDLE_KIND or manifest.get("format") != BUNDLE_FORMAT:
        raise RestoreError("Unsupported multi-store backup manifest")
    metadata_entry = manifest.get("metadata")
    if not isinstance(metadata_entry, dict):
        raise RestoreError("Multi-store backup is missing metadata component")
    consistency = manifest.get("consistency")
    if (
        not isinstance(consistency, dict)
        or consistency.get("method") != CONSISTENCY_METHOD
        or consistency.get("quiescent") is not True
    ):
        raise RestoreError(
            "Backup cross-store consistency cannot be verified (missing/legacy "
            "count-only watermark or non-quiescent backup); failing closed"
        )
    metadata_watermark = consistency.get("metadata_watermark")
    if not isinstance(metadata_watermark, dict) or (
        _json_sha256(metadata_watermark)
        != str(consistency.get("metadata_watermark_sha256", ""))
    ):
        raise RestoreError("Backup metadata logical state digest is invalid")
    if not str(consistency.get("qdrant_state_sha256", "")):
        raise RestoreError("Backup Qdrant logical state digest is missing")
    qdrant_states = consistency.get("qdrant_collection_states") or {}
    if not isinstance(qdrant_states, dict):
        raise RestoreError("Backup Qdrant collection state metadata is invalid")
    if _json_sha256(qdrant_states) != str(consistency.get("qdrant_state_sha256", "")):
        raise RestoreError("Backup Qdrant logical state digest mismatch")
    metadata_dir = _safe_relative_path(
        backup, metadata_entry.get("manifest"), label="metadata manifest"
    ).parent
    metadata_manifest = _validate_metadata_manifest(metadata_dir)
    deletion_ledger_entries = _verify_backup_deletion_ledger(manifest, backup)
    db_type = str(getattr(config, "db_type", "sqlite")).lower()
    backup_dialect = str(metadata_entry.get("dialect", "sqlite")).lower()
    if backup_dialect != db_type:
        raise RestoreError(
            f"Backup metadata dialect {backup_dialect!r} does not match configured "
            f"DB_TYPE={db_type!r}"
        )
    graph_record = manifest.get("graph")
    graph_source: Optional[Path] = None
    if graph_record:
        if not isinstance(graph_record, dict):
            raise RestoreError("Invalid graph component in multi-store backup")
        if str(graph_record.get("sha256", "")) != str(
            consistency.get("graph_sha256", "")
        ):
            raise RestoreError("Backup graph digest does not match consistency record")
        graph_source = _safe_relative_path(backup, graph_record.get("file"), label="graph")
        if _sha256(graph_source) != str(graph_record.get("sha256", "")):
            raise RestoreError("Checksum mismatch for graph backup file")
        try:
            json.loads(graph_source.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise RestoreError(f"Graph backup JSON is invalid: {exc}") from exc
    elif consistency.get("graph_sha256") is not None:
        raise RestoreError("Backup graph digest recorded but graph component missing")
    qdrant_records = manifest.get("qdrant") or []
    if not isinstance(qdrant_records, list):
        raise RestoreError("Invalid qdrant section in multi-store backup")
    verified_qdrant: list[tuple[dict[str, Any], Path]] = []
    seen_collections: set[str] = set()
    for record in qdrant_records:
        if not isinstance(record, dict):
            raise RestoreError("Invalid qdrant backup record")
        collection = str(record.get("collection", ""))
        if not collection or "/" in collection or "\\" in collection or collection in {".", ".."}:
            raise RestoreError(f"Unsafe qdrant collection name in backup: {collection!r}")
        if collection in seen_collections:
            raise RestoreError(f"Duplicate qdrant collection in backup: {collection!r}")
        seen_collections.add(collection)
        source = _safe_relative_path(
            backup, record.get("file"), label=f"qdrant snapshot {collection}"
        )
        if _sha256(source) != str(record.get("sha256", "")):
            raise RestoreError(f"Checksum mismatch for qdrant snapshot {source.name}")
        state_digest = str(record.get("state_sha256", ""))
        if (
            len(state_digest) != 64
            or any(ch not in "0123456789abcdef" for ch in state_digest.lower())
        ):
            raise RestoreError(
                f"Qdrant backup record for {collection} lacks verified logical state digest; "
                "failing closed"
            )
        expected_state = qdrant_states.get(collection)
        if not isinstance(expected_state, dict):
            raise RestoreError(
                f"Qdrant collection {collection} is missing from backup consistency state"
            )
        if (
            str(expected_state.get("state_sha256", "")) != state_digest
            or int(expected_state.get("points", -1)) != int(record.get("points_at_backup", -1))
        ):
            raise RestoreError(
                f"Qdrant collection {collection} record does not match backup consistency digest"
            )
        verified_qdrant.append((record, source))
    if verified_qdrant and qdrant_store is None:
        raise RestoreError(
            "Backup contains Qdrant snapshots but no qdrant_store was supplied for restore"
        )

    derived_entries = manifest.get("derived_collections") or []
    if not isinstance(derived_entries, list):
        raise RestoreError("Invalid derived_collections section in multi-store backup")
    purge_candidates: list[str] = []
    for entry in derived_entries:
        if not isinstance(entry, dict):
            raise RestoreError("Invalid derived span collection entry in backup")
        collection = str(entry.get("collection", ""))
        if collection:
            if "/" in collection or "\\" in collection or collection in {".", ".."}:
                raise RestoreError(
                    f"Unsafe derived span collection name in backup: {collection!r}"
                )
            if not entry.get("included_in_backup") and collection not in seen_collections:
                if collection not in purge_candidates:
                    purge_candidates.append(collection)
    # Legacy backups or new derived candidates absent from the backup must purge
    # any live stale span collection rather than leave newer spans behind.
    base_collections = [
        str(record.get("collection"))
        for record in qdrant_records
        if isinstance(record, dict) and record.get("role", "primary") == "primary"
    ]
    for candidate in _derived_span_candidates(config, base_collections):
        if candidate not in seen_collections and candidate not in purge_candidates:
            purge_candidates.append(candidate)

    if db_type == "sqlite":
        backup_kinds = {
            str(entry.get("kind")) for entry in metadata_manifest.get("files", [])
        }
        if not force and not skip_existing_guard:
            existing: list[str] = []
            if "auth" in backup_kinds:
                auth_target = Path(
                    str(auth_path or getattr(config, "sqlite_path", "") or "")
                ).expanduser()
                if auth_target.exists():
                    existing.append(str(auth_target))
            if "jobs" in backup_kinds:
                jobs_target = Path(
                    str(jobs_path or getattr(config, "jobs_sqlite_path", "") or "")
                ).expanduser()
                if jobs_target.exists():
                    existing.append(str(jobs_target))
            if existing:
                raise RestoreError(
                    "Refusing to overwrite existing metadata files without force: "
                    f"{existing}. Pass force=True (CLI: --force) after confirming a backup."
                )
    elif not force and not skip_existing_guard:
        raise RestoreError(
            "PostgreSQL metadata restore is destructive; pass force=True (CLI: --force)"
        )

    raw_graph_target = (
        graph_path
        if graph_path is not None
        else getattr(config, "graph_persistence_path", None)
    )
    if graph_source is not None and not raw_graph_target:
        raise RestoreError("Backup contains graph state but no graph_path was supplied")
    return {
        "manifest": manifest,
        "manifest_path": manifest_path,
        "manifest_sha256": _sha256(manifest_path),
        "metadata_dir": metadata_dir,
        "metadata_manifest": metadata_manifest,
        "deletion_ledger_entries": deletion_ledger_entries,
        "db_type": db_type,
        "graph_record": graph_record,
        "graph_source": graph_source,
        "raw_graph_target": raw_graph_target,
        "verified_qdrant": verified_qdrant,
        "purge_candidates": purge_candidates,
    }


def _run_awaitable(value: Any) -> Any:
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(value)
    finally:
        loop.close()


def _await_if_needed(value: Any) -> Any:
    if not inspect.isawaitable(value):
        return value
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _run_awaitable(value)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(_run_awaitable, value).result()


def _restored_tombstone_ids(
    config: Any,
    db_type: str,
    metadata_targets: dict[str, str],
) -> set[str]:
    if db_type == "sqlite":
        auth = metadata_targets.get("auth")
        if not auth:
            return set()
        path = Path(auth).expanduser()
        if not path.is_file():
            raise RestoreError(f"Restored SQLite auth metadata missing for tombstone verification: {path}")
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_tombstones'"
            ).fetchone()
            if table is None:
                return set()
            return {str(row[0]) for row in conn.execute("SELECT memory_id FROM memory_tombstones")}
        except sqlite3.Error as exc:
            raise RestoreError(f"Cannot verify restored tombstones: {type(exc).__name__}: {exc}") from exc
        finally:
            conn.close()
    try:
        import psycopg2

        conn = psycopg2.connect(
            host=str(getattr(config, "postgres_host", "localhost")),
            port=int(getattr(config, "postgres_port", 5432)),
            dbname=str(getattr(config, "postgres_db", "hippocampai")),
            user=str(getattr(config, "postgres_user", "hippocampai")),
            password=str(getattr(config, "postgres_password", "")),
            connect_timeout=5,
        )
    except Exception as exc:  # noqa: BLE001
        raise RestoreError(
            f"Cannot connect to PostgreSQL for restored tombstone verification: {type(exc).__name__}"
        ) from exc
    try:
        conn.autocommit = True
        cur = conn.cursor()
        try:
            cur.execute("SELECT to_regclass('public.memory_tombstones')")
            row = cur.fetchone()
            if not row or row[0] is None:
                return set()
            cur.execute("SELECT memory_id FROM memory_tombstones")
            return {str(item[0]) for item in cur.fetchall() or []}
        finally:
            cur.close()
    except RestoreError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise RestoreError(
            f"Cannot verify restored PostgreSQL tombstones: {type(exc).__name__}: {exc}"
        ) from exc
    finally:
        conn.close()


def _point_references_any_id(point: Any, forbidden_ids: set[str]) -> bool:
    if not forbidden_ids:
        return False
    if not isinstance(point, dict):
        return False
    if str(point.get("id")) in forbidden_ids:
        return True

    def _walk(value: Any) -> bool:
        if isinstance(value, str):
            return value in forbidden_ids
        if isinstance(value, dict):
            return any(_walk(item) for item in value.values())
        if isinstance(value, (list, tuple, set)):
            return any(_walk(item) for item in value)
        return False

    return _walk(point.get("payload") or {})


def _scrub_and_verify_tombstones(
    qdrant_store: Any,
    restored_collections: Sequence[str],
    tombstone_ids: set[str],
) -> dict[str, Any]:
    if restored_collections and qdrant_store is None:
        raise RestoreError("Tombstone non-resurrection verification requires qdrant_store")
    removed_points: list[dict[str, str]] = []
    collections_checked: list[str] = []
    for collection in sorted(set(restored_collections)):
        state = _qdrant_consistency_state(qdrant_store, collection)
        if not state["exists"]:
            raise RestoreError(
                f"Restored Qdrant collection {collection} missing during tombstone verification"
            )
        scroll_all = getattr(qdrant_store, "scroll_all", None)
        if not callable(scroll_all):
            raise RestoreError(
                f"Cannot verify restored collection {collection} for tombstone non-resurrection: "
                "store lacks scroll_all; failing closed"
            )
        points = list(scroll_all(collection) or [])
        matches = [
            str(point.get("id"))
            for point in points
            if _point_references_any_id(point, tombstone_ids)
        ]
        if matches:
            delete = getattr(qdrant_store, "delete", None)
            if not callable(delete):
                raise RestoreError(
                    f"Cannot remove resurrected tombstoned points from {collection}: no delete"
                )
            delete(collection, matches)
            for memory_id in matches:
                removed_points.append({"collection": collection, "point_id": memory_id})
            after_points = list(scroll_all(collection) or [])
            remaining = [
                str(point.get("id"))
                for point in after_points
                if _point_references_any_id(point, tombstone_ids)
            ]
            if remaining:
                raise RestoreError(
                    f"Tombstoned memory points still present in restored collection "
                    f"{collection}: {remaining[:8]}"
                )
        collections_checked.append(collection)
    return {
        "tombstones_checked": len(tombstone_ids),
        "collections_checked": collections_checked,
        "removed": removed_points,
        "non_resurrection_verified": True,
    }


def _verify_derived_state_invalidated(config: Any, extra_sqlite: Optional[dict[str, str]]) -> dict[str, Any]:
    derived = extra_sqlite if extra_sqlite is not None else resolve_derived_sqlite_paths(config)
    result = {"lexical_verified": True, "span_state_verified": True}
    lexical = derived.get("lexical")
    if lexical and Path(lexical).expanduser().exists():
        conn = sqlite3.connect(str(Path(lexical).expanduser()))
        try:
            table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='lexical_sync_state'"
            ).fetchone()
            if table is not None:
                stale = conn.execute(
                    "SELECT COUNT(*) FROM lexical_sync_state "
                    "WHERE applied_version != 0 OR initialized != 0"
                ).fetchone()[0]
                if stale:
                    raise RestoreError(
                        "Restored lexical checkpoint was not invalidated; stale index state risk"
                    )
            result["lexical_verified"] = True
        finally:
            conn.close()
    span_state = derived.get("span_state")
    if span_state and Path(span_state).expanduser().exists():
        conn = sqlite3.connect(str(Path(span_state).expanduser()))
        try:
            tables = {
                str(row[0])
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if "span_sync_state" in tables:
                stale = conn.execute(
                    "SELECT COUNT(*) FROM span_sync_state "
                    "WHERE applied_version != 0 OR initialized != 0 OR lease_owner IS NOT NULL"
                ).fetchone()[0]
                if stale:
                    raise RestoreError(
                        "Restored span-index scope state was not invalidated; stale-span risk"
                    )
            for table_name, label in (
                ("span_index_outbox", "span outbox"),
                ("span_deletion_verifications", "span deletion verifications"),
            ):
                if table_name in tables:
                    count = conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
                    if count:
                        raise RestoreError(
                            f"Restored {label} table still contains {count} stale row(s)"
                        )
            result["span_state_verified"] = True
        finally:
            conn.close()
    return result


def _invalidate_restored_runtime_caches(
    qdrant_store: Any,
    cache_store: Any = None,
    cache_invalidator: Optional[Callable[[], Any]] = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "qdrant_caches_cleared": False,
        "cache_store_invalidated": False,
        "cache_invalidator_called": False,
        "external_cache_invalidation_verified": False,
    }
    if qdrant_store is not None:
        invalidate = getattr(qdrant_store, "invalidate_caches", None)
        if not callable(invalidate):
            raise RestoreError(
                "Cannot invalidate restored Qdrant caches: store lacks invalidate_caches; "
                "failing closed"
            )
        invalidate()
        filter_cache = getattr(qdrant_store, "_search_filter_cache", None)
        if isinstance(filter_cache, dict) and filter_cache:
            raise RestoreError("Qdrant search filter cache remained populated after restore")
        nonempty_cache = getattr(qdrant_store, "_collection_nonempty_cache", None)
        if isinstance(nonempty_cache, dict) and nonempty_cache:
            raise RestoreError("Qdrant collection nonempty cache remained populated after restore")
        result["qdrant_caches_cleared"] = True
    if cache_invalidator is not None:
        try:
            _await_if_needed(cache_invalidator())
        except Exception as exc:  # noqa: BLE001
            raise RestoreError(
                f"Cache invalidation hook failed: {type(exc).__name__}: {exc}"
            ) from exc
        result["cache_invalidator_called"] = True
        result["external_cache_invalidation_verified"] = True
    if cache_store is not None:
        clear = getattr(cache_store, "clear", None) or getattr(
            cache_store, "invalidate", None
        )
        if not callable(clear):
            raise RestoreError(
                "Cache store supplied for restore invalidation lacks clear/invalidate"
            )
        try:
            _await_if_needed(clear())
        except Exception as exc:  # noqa: BLE001
            raise RestoreError(
                f"Cache store invalidation failed: {type(exc).__name__}: {exc}"
            ) from exc
        result["cache_store_invalidated"] = True
        result["external_cache_invalidation_verified"] = True
    result["cache_invalidated"] = bool(
        result["qdrant_caches_cleared"]
        or result["cache_store_invalidated"]
        or result["cache_invalidator_called"]
    )
    return result


def _validate_resumed_stages(
    journal: dict[str, Any],
    staging: Path,
    preflight: dict[str, Any],
    *,
    qdrant_store: Any,
    config: Any,
    metadata_targets: dict[str, str],
    expected_stage_names: Sequence[str],
) -> None:
    stages = journal.get("stages")
    if not isinstance(stages, list):
        raise RestoreError("Restore journal stages are invalid; failing closed")
    stage_map: dict[str, dict[str, Any]] = {}
    for item in stages:
        if not isinstance(item, dict) or not item.get("name"):
            raise RestoreError("Restore journal contains invalid stage entry")
        name = str(item["name"])
        if name in stage_map:
            raise RestoreError(f"Restore journal contains duplicate stage {name!r}")
        if name not in expected_stage_names:
            raise RestoreError(
                f"Restore journal stage {name!r} is not part of the validated restore plan"
            )
        stage_map[name] = item
    actions = journal.get("actions") or {}
    if not isinstance(actions, dict):
        raise RestoreError("Restore journal actions are invalid")
    capture_status = stage_map.get("rollback_capture", {}).get("status", "pending")
    if capture_status == "completed":
        _validate_rollback_capture(journal, staging)
        _validate_rollback_destination(journal, config=config, qdrant_store=qdrant_store)
    post_status = stage_map.get("post_restore_verify", {}).get("status", "pending")
    qdrant_records = {str(record["collection"]): record for record, _src in preflight["verified_qdrant"]}
    for collection in preflight["purge_candidates"]:
        name = f"purge_derived:{collection}"
        if stage_map.get(name, {}).get("status") == "completed":
            if qdrant_store is None:
                raise RestoreError("Resume validation requires qdrant_store for purge stages")
            state = _qdrant_consistency_state(qdrant_store, collection)
            if state["exists"]:
                raise RestoreError(
                    f"Completed purge stage for {collection} is no longer valid: collection exists"
                )
    for collection, record in qdrant_records.items():
        name = f"qdrant:{collection}"
        if stage_map.get(name, {}).get("status") != "completed":
            continue
        action = actions.get(name)
        if not isinstance(action, dict):
            raise RestoreError(
                f"Completed Qdrant stage {collection!r} is missing its action record"
            )
        if (
            str(action.get("sha256", "")) != str(record.get("sha256", ""))
            or str(action.get("state_sha256", "")) != str(record.get("state_sha256", ""))
            or str(action.get("collection", collection)) != collection
            or int(action.get("points", -1)) != int(record.get("points_at_backup", -2))
        ):
            raise RestoreError(
                f"Completed Qdrant stage {collection!r} does not match the validated backup"
            )
        if post_status != "completed":
            if qdrant_store is None:
                raise RestoreError("Resume validation requires qdrant_store for completed stages")
            state = _qdrant_consistency_state(qdrant_store, collection)
            if (
                not state["exists"]
                or state["state_sha256"] != str(record["state_sha256"])
                or state["points"] != int(record["points_at_backup"])
            ):
                raise RestoreError(
                    f"Completed Qdrant stage {collection!r} no longer matches the restored "
                    "destination state"
                )
    if stage_map.get("metadata", {}).get("status") == "completed":
        metadata_result = actions.get("metadata")
        if not isinstance(metadata_result, dict) or not metadata_result:
            raise RestoreError("Completed metadata stage is missing its action record")
        if preflight["db_type"] == "sqlite":
            entries = {
                str(entry.get("kind")): entry
                for entry in preflight["metadata_manifest"].get("files", [])
            }
            for kind in ("auth", "jobs"):
                if kind not in entries:
                    continue
                target = metadata_targets.get(kind)
                if not target or not Path(target).expanduser().is_file():
                    raise RestoreError(
                        f"Completed metadata stage target missing for {kind}: {target}"
                    )
                _validate_sqlite_backup(Path(target).expanduser(), label=kind)
                expected_sha = str(entries[kind].get("sha256", ""))
                if expected_sha and _sha256(Path(target).expanduser()) != expected_sha:
                    raise RestoreError(
                        f"Completed metadata stage target for {kind} no longer matches backup"
                    )
        else:
            if not str(metadata_result.get("dialect", "")).startswith("postgres") and not metadata_result.get(
                "restored"
            ):
                raise RestoreError("Completed PostgreSQL metadata stage result is invalid")
    graph_record = preflight.get("graph_record")
    if graph_record and stage_map.get("graph", {}).get("status") == "completed":
        target_raw = preflight.get("raw_graph_target")
        if not target_raw:
            raise RestoreError("Completed graph stage has no validated destination")
        graph_target_path = Path(str(target_raw)).expanduser()
        if not graph_target_path.is_file() or _sha256(graph_target_path) != str(
            graph_record.get("sha256", "")
        ):
            raise RestoreError(
                "Completed graph stage destination no longer matches the validated backup"
            )
    if stage_map.get("post_restore_verify", {}).get("status") == "completed":
        verification = actions.get("post_restore_verify")
        if not isinstance(verification, dict) or not verification.get("verified"):
            raise RestoreError("Completed post-restore verification stage is invalid")


def _verify_backup_deletion_ledger(
    manifest: dict[str, Any], backup: Path
) -> list[dict[str, Any]]:
    record = manifest.get("deletion_ledger")
    if record is None:
        return []
    if not isinstance(record, dict):
        raise RestoreError("Invalid deletion_ledger component in multi-store backup")
    source = _safe_relative_path(
        backup, record.get("file"), label="independent deletion ledger"
    )
    expected = str(record.get("sha256", ""))
    actual = _sha256(source)
    if actual != expected:
        raise RestoreError(
            f"Checksum mismatch for independent deletion ledger: expected {expected}, got {actual}"
        )
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RestoreError(f"Independent deletion ledger JSON is invalid: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("scope") != (
        "independent_durable_deletion_ledger"
    ):
        raise RestoreError("Unsupported independent deletion ledger format")
    entries = payload.get("entries")
    if not isinstance(entries, list):
        raise RestoreError("Independent deletion ledger entries must be a list")
    validated: list[dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, dict) or not str(item.get("memory_id") or ""):
            raise RestoreError("Independent deletion ledger contains invalid entry")
        validated.append(dict(item))
    return validated


def _reconcile_restore_deletion_ledger(
    config: Any,
    db_type: str,
    metadata_targets: dict[str, str],
    control_store: ControlStore,
    backup_entries: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Union backup ledger + current control ledger + restored tombstones.

    The control ledger is independent from restored metadata, so deletions
    performed after an older backup remain authoritative and are replayed back
    into the restored metadata store (and later used to scrub Qdrant).
    """
    backup_added = control_store.merge_entries(list(backup_entries))
    try:
        if db_type == "sqlite":
            auth = metadata_targets.get("auth")
            if not auth:
                raise RestoreError("Restored SQLite metadata target missing for deletion ledger")
            from hippocampai.consistency.store import MutationStore

            store: Any = MutationStore(auth)
        else:
            from hippocampai.consistency.postgres_store import PostgresMutationStore

            store = PostgresMutationStore(config)
        synced = control_store.sync_from_store(store)
        reapplied = control_store.merge_into_store(store)
    except RestoreError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise RestoreError(
            "Deletion ledger replay after restore failed: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    ledger_entries = control_store.list_deletions()
    return {
        "backup_entries": len(backup_entries),
        "backup_entries_added": backup_added,
        "synced_from_restored_metadata": synced,
        "reapplied_to_restored_metadata": reapplied,
        "ledger_entries": len(ledger_entries),
    }


def restore_all_stores(
    backup_dir: str | Path,
    config: Any,
    *,
    qdrant_store: Any = None,
    force: bool = False,
    extra_sqlite: Optional[dict[str, str]] = None,
    auth_path: Optional[str | Path] = None,
    jobs_path: Optional[str | Path] = None,
    graph_path: Optional[str | Path] = None,
    staging_dir: Optional[str | Path] = None,
    auto_rollback: bool = True,
    resume: bool = False,
    cache_store: Any = None,
    cache_invalidator: Optional[Callable[[], Any]] = None,
) -> dict[str, Any]:
    """Acquire the cross-worker restore write barrier, then run staged restore."""
    if not force:
        raise RestoreError(
            "Restoring multi-store durable state is destructive and requires explicit "
            "force authorization; pass force=True (CLI: --force) after verifying the backup"
        )
    backup = Path(backup_dir).expanduser()
    staging = (
        Path(staging_dir).expanduser()
        if staging_dir is not None
        else _default_staging_dir(backup)
    )
    control_store = ControlStore.for_config(config)
    adopt_key = str(staging.resolve())
    barrier = control_store.acquire_write_barrier(
        "restore",
        scope=BARRIER_SCOPE,
        metadata={
            "operation": "restore",
            "staging_dir": adopt_key,
            "adopt_key": adopt_key,
        },
        ttl_seconds=900.0,
        adopt=bool(resume),
        adopt_key=adopt_key,
    )
    try:
        return _restore_all_stores_impl(
            backup_dir,
            config,
            qdrant_store=qdrant_store,
            force=force,
            extra_sqlite=extra_sqlite,
            auth_path=auth_path,
            jobs_path=jobs_path,
            graph_path=graph_path,
            staging_dir=staging_dir,
            auto_rollback=auto_rollback,
            resume=resume,
            cache_store=cache_store,
            cache_invalidator=cache_invalidator,
        )
    finally:
        try:
            control_store.release_write_barrier(barrier["barrier_id"], barrier["owner"])
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to release restore write barrier: %s", type(exc).__name__
            )


def _restore_all_stores_impl(
    backup_dir: str | Path,
    config: Any,
    *,
    qdrant_store: Any = None,
    force: bool = False,
    extra_sqlite: Optional[dict[str, str]] = None,
    auth_path: Optional[str | Path] = None,
    jobs_path: Optional[str | Path] = None,
    graph_path: Optional[str | Path] = None,
    staging_dir: Optional[str | Path] = None,
    auto_rollback: bool = True,
    resume: bool = False,
    cache_store: Any = None,
    cache_invalidator: Optional[Callable[[], Any]] = None,
) -> dict[str, Any]:
    """Staged, destination-bound, resumable and rollback-safe multi-store restore."""
    if not force:
        raise RestoreError(
            "Restoring multi-store durable state is destructive and requires explicit "
            "force authorization; pass force=True (CLI: --force) after verifying the backup"
        )
    backup = Path(backup_dir).expanduser()
    staging = (
        Path(staging_dir).expanduser()
        if staging_dir is not None
        else _default_staging_dir(backup)
    )
    existing_journal = _read_journal(staging)
    if existing_journal is not None:
        if resume:
            if existing_journal.get("backup_dir") != str(backup):
                raise RestoreError("Staging journal belongs to a different backup directory")
            if existing_journal.get("status") == "completed":
                _validate_rollback_capture(existing_journal, staging)
                _validate_rollback_destination(
                    existing_journal, config=config, qdrant_store=qdrant_store
                )
                result = dict(existing_journal.get("result") or {})
                result["resumed"] = True
                return result
            if existing_journal.get("status") == "rolled_back":
                raise RestoreError(
                    "Staging journal was rolled back; start a new restore without resume"
                )
            if existing_journal.get("status") == "rollback_failed":
                raise RestoreError(
                    "Previous rollback failed; inspect staging journal before retrying"
                )
        else:
            status = existing_journal.get("status")
            if status in {"failed", "running"}:
                raise RestoreError(
                    f"Incomplete restore staging exists at {staging} (status={status}); "
                    "pass resume=True or rollback_restore_staging() first"
                )
            shutil.rmtree(staging, ignore_errors=True)
            existing_journal = None
    preflight = _preflight_restore(
        backup,
        config,
        qdrant_store=qdrant_store,
        force=force,
        extra_sqlite=extra_sqlite,
        auth_path=auth_path,
        jobs_path=jobs_path,
        graph_path=graph_path,
        skip_existing_guard=bool(resume and existing_journal is not None),
    )
    manifest = preflight["manifest"]
    metadata_targets = _metadata_targets(
        config,
        extra_sqlite=extra_sqlite,
        auth_path=auth_path,
        jobs_path=jobs_path,
    )
    qdrant_records = preflight["verified_qdrant"]
    purge_candidates = preflight["purge_candidates"]
    touched_collections = list(
        dict.fromkeys(
            [str(record["collection"]) for record, _source in qdrant_records]
            + purge_candidates
        )
    )
    configured_base = [
        str(name)
        for name in (
            getattr(config, "collection_facts", None),
            getattr(config, "collection_prefs", None),
        )
        if name
    ]
    binding_collections = sorted(
        set(touched_collections)
        | set(configured_base)
        | set(_derived_span_candidates(config, configured_base))
    )
    destination_binding = _destination_binding(
        config,
        qdrant_store,
        db_type=preflight["db_type"],
        metadata_targets=metadata_targets,
        graph_target=preflight["raw_graph_target"],
        collections=binding_collections,
    )
    stage_names = (
        ["rollback_capture"]
        + [f"purge_derived:{collection}" for collection in purge_candidates]
        + [f"qdrant:{record['collection']}" for record, _source in qdrant_records]
        + ["metadata"]
        + (["graph"] if preflight["graph_record"] else [])
        + ["cache_invalidation", "post_restore_verify"]
    )
    if resume and existing_journal is not None:
        journal = existing_journal
        if journal.get("backup_manifest_sha256") != preflight["manifest_sha256"]:
            raise RestoreError("Backup manifest changed since staging journal was created")
        if journal.get("destination_binding") != destination_binding:
            raise RestoreError(
                "Restore journal destination binding mismatch (infrastructure, database "
                "identity, collection names or target paths changed); failing closed"
            )
        _validate_resumed_stages(
            journal,
            staging,
            preflight,
            qdrant_store=qdrant_store,
            config=config,
            metadata_targets=metadata_targets,
            expected_stage_names=stage_names,
        )
    else:
        journal = {
            "kind": JOURNAL_KIND,
            "version": JOURNAL_VERSION,
            "backup_dir": str(backup),
            "backup_manifest_sha256": preflight["manifest_sha256"],
            "destination_binding": destination_binding,
            "destination_binding_sha256": destination_binding["sha256"],
            "status": "running",
            "created_at": _iso(_utcnow()),
            "updated_at": _iso(_utcnow()),
            "error": None,
            "stages": [],
            "actions": {},
            "rollback": None,
            "rollback_result": None,
            "result": None,
            "touched_collections": touched_collections,
        }
        staging.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(_journal_path(staging), journal)
    for name in stage_names:
        if not any(item.get("name") == name for item in journal.setdefault("stages", [])):
            journal["stages"].append(
                {"name": name, "status": "pending", "error": None}
            )
    _write_json_atomic(_journal_path(staging), journal)

    current_stage = "rollback_capture"
    try:
        if _stage_status(journal, "rollback_capture") != "completed":
            current_stage = "rollback_capture"
            _set_stage(journal, staging, "rollback_capture", "running")
            capture = _stage_capture_rollback(
                staging,
                config,
                qdrant_store=qdrant_store,
                touched_collections=touched_collections,
                metadata_targets=metadata_targets,
                raw_graph_target=preflight["raw_graph_target"],
                db_type=preflight["db_type"],
            )
            journal["rollback"] = capture
            journal["actions"]["rollback_capture"] = {
                "collections": sorted(capture.get("qdrant", {})),
                "metadata_kinds": sorted(capture.get("metadata", {}))
                if isinstance(capture.get("metadata"), dict)
                else ["postgres"],
                "graph": bool(capture.get("graph", {}).get("path")),
            }
            _validate_rollback_capture(journal, staging)
            _set_stage(journal, staging, "rollback_capture", "completed")

        purge_actions: list[dict[str, Any]] = []
        for collection in purge_candidates:
            name = f"purge_derived:{collection}"
            if _stage_status(journal, name) == "completed":
                purge_actions.append(journal["actions"].get(name, {}))
                continue
            current_stage = name
            _set_stage(journal, staging, name, "running")
            action = _stage_purge_derived_collection(qdrant_store, collection)
            journal["actions"][name] = action
            purge_actions.append(action)
            journal["actions"]["purge_derived_current"] = purge_actions
            _set_stage(journal, staging, name, "completed")

        qdrant_restored: list[dict[str, Any]] = []
        for record, source in qdrant_records:
            name = f"qdrant:{record['collection']}"
            if _stage_status(journal, name) == "completed":
                qdrant_restored.append(journal["actions"].get(name, {}))
                continue
            current_stage = name
            _set_stage(journal, staging, name, "running")
            restored = _stage_restore_qdrant_collection(qdrant_store, record, source)
            journal["actions"][name] = restored
            qdrant_restored.append(restored)
            journal["actions"]["qdrant_current"] = qdrant_restored
            _set_stage(journal, staging, name, "completed")

        if _stage_status(journal, "metadata") == "completed":
            metadata_result = journal["actions"].get("metadata", {})
        else:
            current_stage = "metadata"
            _set_stage(journal, staging, "metadata", "running")
            metadata_result = _stage_restore_metadata(
                preflight["metadata_dir"],
                config,
                db_type=preflight["db_type"],
                auth_path=auth_path,
                jobs_path=jobs_path,
                extra_sqlite=extra_sqlite,
            )
            journal["actions"]["metadata"] = metadata_result
            _set_stage(journal, staging, "metadata", "completed")

        graph_result: Optional[dict[str, Any]] = None
        if preflight["graph_record"]:
            if _stage_status(journal, "graph") == "completed":
                graph_result = journal["actions"].get("graph")
            else:
                current_stage = "graph"
                _set_stage(journal, staging, "graph", "running")
                graph_result = _stage_restore_graph(
                    preflight["graph_source"],
                    Path(str(preflight["raw_graph_target"])).expanduser(),
                )
                if graph_result.get("sha256") != str(
                    preflight["graph_record"].get("sha256", "")
                ):
                    raise RestoreError("Restored graph destination checksum mismatch")
                journal["actions"]["graph"] = graph_result
                _set_stage(journal, staging, "graph", "completed")

        if _stage_status(journal, "cache_invalidation") == "completed":
            cache_result = journal["actions"].get("cache_invalidation", {})
        else:
            current_stage = "cache_invalidation"
            _set_stage(journal, staging, "cache_invalidation", "running")
            cache_result = _invalidate_restored_runtime_caches(
                qdrant_store,
                cache_store=cache_store,
                cache_invalidator=cache_invalidator,
            )
            restore_control = ControlStore.for_config(config)
            cache_generation = restore_control.bump_cache_generation("query")
            cache_result["cache_generation"] = cache_generation
            cache_result["durable_cache_generation_bumped"] = True
            cache_result["cache_invalidated"] = True
            journal["actions"]["cache_invalidation"] = cache_result
            _set_stage(journal, staging, "cache_invalidation", "completed")

        if _stage_status(journal, "post_restore_verify") == "completed":
            verification = journal["actions"].get("post_restore_verify", {})
        else:
            current_stage = "post_restore_verify"
            _set_stage(journal, staging, "post_restore_verify", "running")
            restore_control = ControlStore.for_config(config)
            ledger_reconciliation = _reconcile_restore_deletion_ledger(
                config,
                preflight["db_type"],
                metadata_targets,
                restore_control,
                preflight.get("deletion_ledger_entries", []),
            )
            tombstone_ids = _restored_tombstone_ids(
                config, preflight["db_type"], metadata_targets
            ) | restore_control.deletion_ids()
            restored_collection_names = [
                str(record["collection"]) for record, _source in qdrant_records
            ]
            tombstone_scrub = _scrub_and_verify_tombstones(
                qdrant_store, restored_collection_names, tombstone_ids
            )
            derived_verification = _verify_derived_state_invalidated(
                config, extra_sqlite
            )
            for collection in purge_candidates:
                if qdrant_store is None:
                    raise RestoreError(
                        "Derived stale-span purge verification requires qdrant_store"
                    )
                state = _qdrant_consistency_state(qdrant_store, collection)
                if state.get("exists"):
                    raise RestoreError(
                        f"Derived stale-span collection {collection} still exists after restore"
                    )
            qdrant_post_states: list[dict[str, Any]] = []
            removed_collections = {
                str(item.get("collection")) for item in tombstone_scrub.get("removed", [])
            }
            for record, _source in qdrant_records:
                collection = str(record["collection"])
                state = _qdrant_consistency_state(qdrant_store, collection)
                if not state.get("exists"):
                    raise RestoreError(
                        f"Restored Qdrant collection {collection} missing after restore"
                    )
                if (
                    collection not in removed_collections
                    and state.get("state_sha256") != str(record.get("state_sha256", ""))
                ):
                    raise RestoreError(
                        f"Restored Qdrant collection {collection} state changed unexpectedly"
                    )
                qdrant_post_states.append(
                    {
                        "collection": collection,
                        "points": state["points"],
                        "state_sha256": state["state_sha256"],
                        "state_matches_backup": (
                            state.get("state_sha256") == str(record.get("state_sha256", ""))
                        ),
                    }
                )
            if preflight["graph_record"]:
                graph_target = Path(str(preflight["raw_graph_target"])).expanduser()
                if not graph_target.is_file() or _sha256(graph_target) != str(
                    preflight["graph_record"].get("sha256", "")
                ):
                    raise RestoreError(
                        "Restored graph destination does not match backup checksum"
                    )
            verification = {
                "verified": True,
                "tombstone_scrub": tombstone_scrub,
                "deletion_ledger": ledger_reconciliation,
                "derived_state": derived_verification,
                "stale_span_collections_purged": list(purge_candidates),
                "qdrant_restored_states": qdrant_post_states,
                "graph_verified": bool(preflight["graph_record"]),
            }
            journal["actions"]["post_restore_verify"] = verification
            _set_stage(journal, staging, "post_restore_verify", "completed")

        result = {
            "backup_dir": str(backup),
            "manifest": str(preflight["manifest_path"]),
            "qdrant": qdrant_restored,
            "metadata": metadata_result,
            "graph": graph_result,
            "excluded_confirmed": manifest.get("excluded", []),
            "derived_span_collections_purged": purge_actions,
            "derived_span_rebuild_required": True,
            "derived_state": manifest.get("derived_state", {}),
            "consistency": manifest.get("consistency", {}),
            "destination_binding": destination_binding,
            "destination_binding_sha256": destination_binding["sha256"],
            "cache_invalidation": cache_result,
            "cache_invalidated": bool(cache_result.get("cache_invalidated")),
            "post_restore_verification": verification,
            "deletion_ledger": verification.get("deletion_ledger"),
            "staging_dir": str(staging),
            "restore_journal": str(_journal_path(staging)),
            "stages": [
                {"name": item["name"], "status": item["status"]}
                for item in journal["stages"]
                if item["name"] != "rollback_capture"
            ],
            "resumed": bool(resume and existing_journal is not None),
        }
        journal["status"] = "completed"
        journal["result"] = result
        journal["error"] = None
        journal["updated_at"] = _iso(_utcnow())
        _write_json_atomic(_journal_path(staging), journal)
        return result
    except Exception as exc:
        error_text = f"{type(exc).__name__}: {exc}"
        if any(item.get("name") == current_stage for item in journal.get("stages", [])):
            _set_stage(journal, staging, current_stage, "failed", error=error_text)
        journal["error"] = f"{current_stage}: {error_text}"
        journal["updated_at"] = _iso(_utcnow())
        mutation_stages = [
            item
            for item in journal.get("stages", [])
            if item.get("name") != "rollback_capture"
            and item.get("status") in {"completed", "running", "failed"}
        ]
        rollback_result: Optional[dict[str, Any]] = None
        if auto_rollback and journal.get("rollback") and mutation_stages:
            try:
                _validate_rollback_capture(journal, staging)
                _validate_rollback_destination(
                    journal, config=config, qdrant_store=qdrant_store
                )
                rollback_result = _perform_rollback(
                    staging, journal, qdrant_store=qdrant_store, config=config
                )
                journal["rollback_result"] = rollback_result
                journal["status"] = "rolled_back"
            except Exception as rollback_exc:  # noqa: BLE001
                journal["status"] = "rollback_failed"
                journal["rollback_error"] = f"{type(rollback_exc).__name__}: {rollback_exc}"
                _write_json_atomic(_journal_path(staging), journal)
                raise RestoreError(
                    f"Restore failed at stage {current_stage}: {error_text}; rollback also "
                    f"failed: {journal['rollback_error']}"
                ) from exc
        elif auto_rollback and not journal.get("rollback"):
            journal["status"] = "failed"
        else:
            journal["status"] = "failed"
        _write_json_atomic(_journal_path(staging), journal)
        suffix = (
            f"; rollback={'ok' if journal.get('status') == 'rolled_back' else 'not-needed'}"
            if auto_rollback
            else f"; staging kept for resume/rollback at {staging}"
        )
        raise RestoreError(
            f"Restore failed at stage {current_stage}: {error_text}{suffix}"
        ) from exc
