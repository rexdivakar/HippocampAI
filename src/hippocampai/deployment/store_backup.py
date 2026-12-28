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

import hashlib
import json
import os
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from hippocampai.deployment.metadata import (
    BackupError,
    RestoreError,
    backup_metadata,
    backup_postgres_metadata,
    restore_metadata,
    restore_postgres_metadata,
)

BUNDLE_FORMAT = 1
BUNDLE_KIND = "hippocampai-multi-store-backup"
JOURNAL_KIND = "hippocampai-multi-store-restore-journal"
JOURNAL_VERSION = 1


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
        cols = {
            str(row[1]) for row in conn.execute(f'PRAGMA table_info("{name}")').fetchall()
        }
        if not cols:
            continue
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
        row = conn.execute(f'SELECT {", ".join(exprs)} FROM "{name}"').fetchone()
        entry: dict[str, Any] = {"row_count": int(row[0])}
        for index, col in enumerate(timestamp_cols, start=1):
            entry[f"max_{col}"] = str(row[index]) if row[index] is not None else ""
        cursor = 1 + len(timestamp_cols)
        if name in {"memory_entity_versions", "memory_tenant_versions"} and "version" in cols:
            entry["sum_version"] = int(row[cursor])
            cursor += 1
        if "seq" in cols:
            entry["max_seq"] = int(row[cursor])
        tables[name] = entry
    return {"data_version": data_version, "tables": tables}


def _postgres_logical_state(conn: Any) -> dict[str, Any]:
    cur = conn.cursor()
    tables: dict[str, Any] = {}
    for table in (
        "memory_mutations",
        "memory_tombstones",
        "memory_entity_versions",
        "memory_tenant_versions",
        "memory_change_log",
        "lifecycle_state",
    ):
        cur.execute("SELECT to_regclass(%s)", (table,))
        row = cur.fetchone()
        if not row or row[0] is None:
            continue
        try:
            cur.execute(
                f"SELECT COUNT(*), COALESCE(MAX(updated_at), '') FROM {table}"
                if table not in {"memory_tombstones", "memory_change_log"}
                else (
                    f"SELECT COUNT(*), COALESCE(MAX(deleted_at), '') FROM {table}"
                    if table == "memory_tombstones"
                    else f"SELECT COUNT(*), COALESCE(MAX(created_at), '') FROM {table}"
                )
            )
            count, max_ts = cur.fetchone()
            tables[table] = {"row_count": int(count), "max_timestamp": str(max_ts or "")}
        except Exception:  # noqa: BLE001
            # Older deployments may not have all optional tables.
            try:
                cur.execute(f"SELECT COUNT(*) FROM {table}")
                tables[table] = {"row_count": int(cur.fetchone()[0])}
            except Exception:  # noqa: BLE001
                conn.rollback()
    cur.close()
    return {"tables": tables}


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
            conn = self._open_sqlite(label, path) if open_missing or label in self._conns else None
            if conn is None:
                conn = self._open_sqlite(label, path)
            try:
                files[label] = {"exists": True, **_sqlite_logical_state(conn)}
            except sqlite3.Error as exc:
                files[label] = {"exists": True, "error": f"{type(exc).__name__}: {exc}"}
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
        conn = self._open_postgres()
        return {"dialect": "postgres", "state": _postgres_logical_state(conn)}

    def _capture(self) -> dict[str, Any]:
        if self.db_type == "sqlite":
            return self._capture_sqlite(open_missing=True)
        return self._capture_postgres()

    def __enter__(self) -> "_StoreWatermarkGuard":
        self.initial = self._capture()
        return self

    def verify_unchanged(self) -> tuple[bool, dict[str, Any]]:
        if self.db_type == "sqlite":
            current = self._capture_sqlite()
        else:
            current = self._capture_postgres()
        changed: dict[str, Any] = {}
        if self.initial != current:
            initial_files = self.initial.get("files", {})
            current_files = current.get("files", {})
            if self.db_type == "sqlite":
                for label in sorted(set(initial_files) | set(current_files)):
                    if initial_files.get(label) != current_files.get(label):
                        changed[label] = {
                            "before": initial_files.get(label, {}).get("data_version")
                            or initial_files.get(label, {}).get("exists"),
                            "after": current_files.get(label, {}).get("data_version")
                            or current_files.get(label, {}).get("exists"),
                        }
            else:
                changed = {"postgres": {"before": self.initial, "after": current}}
        return self.initial == current, changed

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


def _stage_backup_qdrant_collection(
    qdrant_store: Any,
    collection: str,
    out: Path,
    *,
    role: str,
) -> dict[str, Any]:
    points_before = (
        int(qdrant_store.count_points(collection))
        if hasattr(qdrant_store, "count_points")
        else None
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
    points_after = (
        int(qdrant_store.count_points(collection))
        if hasattr(qdrant_store, "count_points")
        else None
    )
    if points_before is not None and points_after is not None and points_before != points_after:
        raise BackupError(
            f"Qdrant collection {collection} changed during snapshot "
            f"({points_before} -> {points_after} points); quiesce writes or retry"
        )
    return {
        "kind": "qdrant_snapshot",
        "role": role,
        "collection": collection,
        "snapshot_name": snapshot_name,
        "file": str(destination.relative_to(out)),
        "sha256": sha,
        "size_bytes": destination.stat().st_size,
        "points_at_backup": points_before,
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
    out.mkdir(parents=True, exist_ok=True)
    db_type = str(getattr(config, "db_type", "sqlite")).lower()
    derived = (
        extra_sqlite
        if extra_sqlite is not None
        else resolve_derived_sqlite_paths(config)
    )
    base_collections = [str(name) for name in (collections or ())]
    derived_candidates = _derived_span_candidates(config, base_collections)
    try:
        with _StoreWatermarkGuard(config, derived) as watermark_guard:
            metadata_dir = out / "metadata"
            _, metadata_entry = _stage_backup_metadata(
                config, metadata_dir, derived=derived, db_type=db_type
            )
            qdrant_records: list[dict[str, Any]] = []
            qdrant_skipped: list[dict[str, Any]] = []
            derived_collections: list[dict[str, Any]] = []
            qdrant_point_counts: dict[str, int] = {}
            backed_up_qdrant = set(base_collections) | set(derived_candidates)
            if qdrant_store is not None:
                for collection in base_collections:
                    if hasattr(qdrant_store, "collection_exists") and not qdrant_store.collection_exists(
                        collection
                    ):
                        qdrant_skipped.append(
                            {"collection": collection, "reason": "collection_missing"}
                        )
                        continue
                    record = _stage_backup_qdrant_collection(
                        qdrant_store, collection, out, role="primary"
                    )
                    qdrant_records.append(record)
                    if record.get("points_at_backup") is not None:
                        qdrant_point_counts[collection] = int(record["points_at_backup"])
                for collection in derived_candidates:
                    exists = bool(
                        not hasattr(qdrant_store, "collection_exists")
                        or qdrant_store.collection_exists(collection)
                    )
                    if exists:
                        record = _stage_backup_qdrant_collection(
                            qdrant_store, collection, out, role="derived_span"
                        )
                        qdrant_records.append(record)
                        if record.get("points_at_backup") is not None:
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

            raw_graph_path = (
                graph_path
                if graph_path is not None
                else getattr(config, "graph_persistence_path", None)
            )
            graph_record = _stage_backup_graph(raw_graph_path, out)

            unchanged, changed = watermark_guard.verify_unchanged()
            if not unchanged:
                raise BackupError(
                    "Live metadata stores changed during backup (logical watermark "
                    f"mismatch: {changed}); quiesce writes or retry"
                )
            consistency = {
                "method": "verified_logical_watermarks",
                "quiescent": True,
                "metadata_watermark": watermark_guard.initial,
                "metadata_watermark_sha256": _json_sha256(watermark_guard.initial),
                "qdrant_point_counts": qdrant_point_counts,
                "qdrant_collections_checked": sorted(backed_up_qdrant)
                if qdrant_store is not None
                else [],
                "graph_sha256": graph_record.get("sha256") if graph_record else None,
            }

        manifest = {
            "format": BUNDLE_FORMAT,
            "kind": BUNDLE_KIND,
            "created_at": _iso(_utcnow()),
            "metadata": metadata_entry,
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
                "Backup checksums and logical watermarks are verified before publishing.",
                "Restore stages all work with a persistent journal and rollback safety copies.",
                "restore-all requires --force for populated metadata targets.",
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
        if hasattr(qdrant_store, "collection_exists") and not qdrant_store.collection_exists(
            collection
        ):
            capture["qdrant"][collection] = {"existed": False}
            continue
        points = (
            int(qdrant_store.count_points(collection))
            if hasattr(qdrant_store, "count_points")
            else None
        )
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
        capture["qdrant"][collection] = {
            "existed": True,
            "points": points,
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
    if _sha256(source) != expected_sha:
        raise RestoreError(f"Checksum mismatch for qdrant snapshot {source.name}")
    if not qdrant_store.upload_snapshot(collection, source):
        raise RestoreError(f"Qdrant snapshot upload failed for {collection}")
    expected_points = record.get("points_at_backup")
    if expected_points is not None and hasattr(qdrant_store, "count_points"):
        actual_points = int(qdrant_store.count_points(collection))
        if actual_points != int(expected_points):
            raise RestoreError(
                f"Restored Qdrant collection {collection} has {actual_points} points, "
                f"expected {expected_points}"
            )
    return {
        "collection": collection,
        "role": record.get("role", "primary"),
        "snapshot_name": record.get("snapshot_name"),
        "sha256": expected_sha,
        "points": expected_points,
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
            if not qdrant_store.upload_snapshot(collection, source):
                raise RestoreError(f"Rollback Qdrant upload failed for {collection}")
            expected_points = info.get("points")
            if expected_points is not None and hasattr(qdrant_store, "count_points"):
                actual = int(qdrant_store.count_points(collection))
                if actual != int(expected_points):
                    raise RestoreError(
                        f"Rollback Qdrant count mismatch for {collection}: "
                        f"{actual} != {int(expected_points)}"
                    )
            restored_qdrant.append({"collection": collection, "restored": True})
        else:
            exists = (
                qdrant_store.collection_exists(collection)
                if hasattr(qdrant_store, "collection_exists")
                else False
            )
            if exists:
                if not hasattr(qdrant_store, "delete_collection"):
                    raise RestoreError(
                        f"Cannot remove rollback collection {collection}: no delete_collection"
                    )
                qdrant_store.delete_collection(collection)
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
    return {
        "qdrant": restored_qdrant,
        "metadata": metadata_result,
        "graph": graph_result,
        "rolled_back_at": _iso(_utcnow()),
    }


def rollback_restore_staging(
    staging_dir: str | Path,
    *,
    qdrant_store: Any = None,
    config: Any = None,
) -> dict[str, Any]:
    """Explicitly roll back a staged restore using persisted safety captures."""
    staging = Path(staging_dir).expanduser()
    journal = _read_journal(staging)
    if journal is None:
        raise RestoreError(f"Restore journal not found in {staging}")
    if journal.get("status") == "rolled_back":
        return journal.get("rollback_result") or {"status": "rolled_back"}
    result = _perform_rollback(staging, journal, qdrant_store=qdrant_store, config=config)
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
    metadata_dir = _safe_relative_path(
        backup, metadata_entry.get("manifest"), label="metadata manifest"
    ).parent
    metadata_manifest = _validate_metadata_manifest(metadata_dir)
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
        graph_source = _safe_relative_path(backup, graph_record.get("file"), label="graph")
        if _sha256(graph_source) != str(graph_record.get("sha256", "")):
            raise RestoreError("Checksum mismatch for graph backup file")
        try:
            json.loads(graph_source.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise RestoreError(f"Graph backup JSON is invalid: {exc}") from exc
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
        "db_type": db_type,
        "graph_record": graph_record,
        "graph_source": graph_source,
        "raw_graph_target": raw_graph_target,
        "verified_qdrant": verified_qdrant,
        "purge_candidates": purge_candidates,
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
) -> dict[str, Any]:
    """Staged, resumable and rollback-safe multi-store restore."""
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
    if resume and existing_journal is not None:
        if existing_journal.get("backup_manifest_sha256") != preflight["manifest_sha256"]:
            from hippocampai.deployment.metadata import RestoreError as _RestoreError

            raise _RestoreError("Backup manifest changed since staging journal was created")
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
    if resume and existing_journal is not None:
        journal = existing_journal
    else:
        journal = {
            "kind": JOURNAL_KIND,
            "version": JOURNAL_VERSION,
            "backup_dir": str(backup),
            "backup_manifest_sha256": preflight["manifest_sha256"],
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
    stage_names = (
        ["rollback_capture"]
        + [f"purge_derived:{collection}" for collection in purge_candidates]
        + [f"qdrant:{record['collection']}" for record, _source in qdrant_records]
        + ["metadata"]
        + (["graph"] if preflight["graph_record"] else [])
    )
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
                journal["actions"]["graph"] = graph_result
                _set_stage(journal, staging, "graph", "completed")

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
            "consistency": manifest.get(
                "consistency", {"legacy_backup": True, "quiescent": None}
            ),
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
