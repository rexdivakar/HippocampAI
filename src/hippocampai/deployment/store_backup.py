"""Coordinated multi-store backup and restore (metadata, Qdrant, graph JSON).

SQLite auth/jobs/derived state and PostgreSQL metadata use the existing
checksummed metadata backup helpers. Qdrant collection snapshots are created,
downloaded with authenticated HTTP streaming and checksummed in the bundle;
graph persistence JSON is copied and checksummed. Redis is excluded explicitly
because it is a disposable cache rebuilt from durable stores.

Every component is pre-validated (safe relative paths, SHA-256, SQLite
integrity, JSON parse) before any live store is modified. Restore still
requires ``force=True`` for populated metadata targets, matching the metadata
CLI safety contract.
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


def _safe_relative_path(root: Path, raw: Any, *, label: str) -> Path:
    text = str(raw or "")
    if not text or text.startswith("/") or "\\" in text:
        raise RestoreError(f"Unsafe relative path for {label}: {text!r}")
    candidate = (root / text).resolve()
    root_resolved = root.resolve()
    if root_resolved != candidate and root_resolved not in candidate.parents:
        raise RestoreError(f"Path escapes backup directory for {label}: {text!r}")
    if not candidate.is_file():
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
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        check = conn.execute("PRAGMA integrity_check").fetchone()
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


def backup_all_stores(
    config: Any,
    output_dir: str | Path,
    *,
    qdrant_store: Any = None,
    collections: Optional[Sequence[str]] = None,
    extra_sqlite: Optional[dict[str, str]] = None,
    graph_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Create one checksummed backup bundle across metadata, Qdrant and graph."""
    out = Path(output_dir).expanduser()
    out_existed = out.exists()
    if out.exists() and any(out.iterdir()):
        raise BackupError(f"Backup output directory already exists and is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    try:
        metadata_dir = out / "metadata"
        db_type = str(getattr(config, "db_type", "sqlite")).lower()
        if db_type == "sqlite":
            derived = (
                extra_sqlite
                if extra_sqlite is not None
                else resolve_derived_sqlite_paths(config)
            )
            metadata_manifest = backup_metadata(
                config.sqlite_path,
                getattr(config, "jobs_sqlite_path", None),
                metadata_dir,
                extra_sqlite=derived,
            )
            metadata_entry: dict[str, Any] = {
                "dialect": "sqlite",
                "manifest": "metadata/manifest.json",
                "files": [entry["kind"] for entry in metadata_manifest.get("files", [])],
            }
        else:
            metadata_manifest = backup_postgres_metadata(config, metadata_dir)
            metadata_entry = {
                "dialect": "postgres",
                "manifest": "metadata/manifest.json",
                "files": [entry["kind"] for entry in metadata_manifest.get("files", [])],
            }

        qdrant_records: list[dict[str, Any]] = []
        qdrant_skipped: list[dict[str, Any]] = []
        if qdrant_store is not None:
            for collection in collections or ():
                if hasattr(qdrant_store, "collection_exists") and not qdrant_store.collection_exists(
                    collection
                ):
                    qdrant_skipped.append(
                        {"collection": collection, "reason": "collection_missing"}
                    )
                    continue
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
                    raise BackupError(
                        f"Qdrant snapshot download did not create {destination}"
                    )
                sha = (
                    str(info.get("sha256"))
                    if isinstance(info, dict) and info.get("sha256")
                    else _sha256(destination)
                )
                if _sha256(destination) != sha:
                    raise BackupError(
                        f"Qdrant snapshot checksum mismatch after download: {destination}"
                    )
                points = None
                if hasattr(qdrant_store, "count_points"):
                    points = int(qdrant_store.count_points(collection))
                qdrant_records.append(
                    {
                        "kind": "qdrant_snapshot",
                        "collection": collection,
                        "snapshot_name": snapshot_name,
                        "file": str(destination.relative_to(out)),
                        "sha256": sha,
                        "size_bytes": destination.stat().st_size,
                        "points_at_backup": points,
                    }
                )

        graph_record: Optional[dict[str, Any]] = None
        raw_graph_path = (
            graph_path
            if graph_path is not None
            else getattr(config, "graph_persistence_path", None)
        )
        if raw_graph_path:
            graph_source = Path(str(raw_graph_path)).expanduser()
            if graph_source.exists():
                if not graph_source.is_file():
                    raise BackupError(f"Graph persistence path is not a file: {graph_source}")
                try:
                    json.loads(graph_source.read_text(encoding="utf-8"))
                except (ValueError, OSError) as exc:
                    raise BackupError(f"Graph persistence JSON is unreadable: {exc}") from exc
                graph_destination = out / "graph" / "knowledge_graph.json"
                graph_destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(graph_source, graph_destination)
                os.chmod(graph_destination, 0o600)
                graph_record = {
                    "file": str(graph_destination.relative_to(out)),
                    "sha256": _sha256(graph_destination),
                    "size_bytes": graph_destination.stat().st_size,
                }

        manifest = {
            "format": BUNDLE_FORMAT,
            "kind": BUNDLE_KIND,
            "created_at": _iso(_utcnow()),
            "metadata": metadata_entry,
            "qdrant": qdrant_records,
            "qdrant_skipped": qdrant_skipped,
            "graph": graph_record,
            "excluded": [
                {
                    "store": "redis",
                    "reason": "disposable cache; rebuilds from Qdrant vectors and metadata",
                }
            ],
            "restore_notes": [
                "Backup checksums are verified before any live store is modified.",
                "restore-all requires --force for populated metadata targets.",
                "Qdrant snapshots are uploaded with priority=snapshot; verify counts afterwards.",
            ],
        }
        manifest_path = out / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.chmod(manifest_path, 0o600)
        return {**manifest, "backup_dir": str(out), "manifest": str(manifest_path)}
    except Exception:
        shutil.rmtree(out, ignore_errors=True)
        if out_existed:
            out.mkdir(parents=True, exist_ok=True)
        raise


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
) -> dict[str, Any]:
    """Verify every component first, then restore Qdrant, metadata and graph."""
    backup = Path(backup_dir).expanduser()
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
    for record in qdrant_records:
        if not isinstance(record, dict):
            raise RestoreError("Invalid qdrant backup record")
        collection = str(record.get("collection", ""))
        if not collection or "/" in collection or "\\" in collection or collection in {".", ".."}:
            raise RestoreError(f"Unsafe qdrant collection name in backup: {collection!r}")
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

    # Preflight metadata target guards and graph target before touching Qdrant.
    if db_type == "sqlite":
        backup_kinds = {
            str(entry.get("kind")) for entry in metadata_manifest.get("files", [])
        }
        if not force:
            existing: list[str] = []
            if "auth" in backup_kinds:
                candidate = Path(
                    str(auth_path or getattr(config, "sqlite_path", "") or "")
                ).expanduser()
                if candidate.exists():
                    existing.append(str(candidate))
            if "jobs" in backup_kinds:
                candidate = Path(
                    str(jobs_path or getattr(config, "jobs_sqlite_path", "") or "")
                ).expanduser()
                if candidate.exists():
                    existing.append(str(candidate))
            if existing:
                raise RestoreError(
                    "Refusing to overwrite existing metadata files without force: "
                    f"{existing}. Pass force=True (CLI: --force) after confirming a backup."
                )
    elif not force:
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

    qdrant_restored: list[dict[str, Any]] = []
    for record, source in verified_qdrant:
        collection = str(record["collection"])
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
        qdrant_restored.append(
            {
                "collection": collection,
                "snapshot_name": record.get("snapshot_name"),
                "sha256": record.get("sha256"),
                "points": expected_points,
            }
        )

    if db_type == "sqlite":
        derived = (
            extra_sqlite if extra_sqlite is not None else resolve_derived_sqlite_paths(config)
        )
        metadata_result = restore_metadata(
            metadata_dir,
            auth_path or config.sqlite_path,
            jobs_path or getattr(config, "jobs_sqlite_path", None),
            force=force,
            extra_sqlite=derived,
        )
    else:
        metadata_result = restore_postgres_metadata(metadata_dir, config, force=force)

    graph_result: Optional[dict[str, Any]] = None
    if graph_source is not None:
        target = Path(str(raw_graph_target)).expanduser()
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
        graph_result = {
            "restored": str(target),
            "sha256": _sha256(target),
            "pre_restore_backup": pre_restore,
        }

    return {
        "backup_dir": str(backup),
        "manifest": str(manifest_path),
        "qdrant": qdrant_restored,
        "metadata": metadata_result,
        "graph": graph_result,
        "excluded_confirmed": manifest.get("excluded", []),
    }
