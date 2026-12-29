"""Command-line interface for deployment profiles and metadata operations.

Examples:
    python -m hippocampai.deployment status
    python -m hippocampai.deployment migrate
    python -m hippocampai.deployment backup --output /backups/metadata
    python -m hippocampai.deployment cleanup-backups /backups --max-backups 7
    python -m hippocampai.deployment restore /backups/metadata --force
    python -m hippocampai.deployment profile
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any, Callable, Optional, Sequence

from hippocampai.config import Config
from hippocampai.deployment.metadata import (
    MetadataError,
    backup_metadata,
    backup_postgres_metadata,
    cleanup_metadata_backups,
    migrate_metadata,
    migration_status,
    restore_metadata,
    restore_postgres_metadata,
    rollback_metadata,
)
from hippocampai.deployment.portable_migration import (
    PortableMigrationError,
    migrate_postgres_to_sqlite,
)
from hippocampai.deployment.profiles import validate_deployment_profile
from hippocampai.deployment.store_backup import (
    backup_all_stores,
    restore_all_stores,
    rollback_restore_staging,
)


def _config(args: argparse.Namespace) -> Config:
    config = Config()
    if getattr(args, "sqlite_path", None):
        config.sqlite_path = args.sqlite_path
    if getattr(args, "jobs_path", None):
        config.jobs_sqlite_path = args.jobs_path
    if getattr(args, "db_type", None):
        config.db_type = args.db_type
    return config


def _derived_sqlite_paths(config: Config) -> dict[str, str]:
    """Resolve optional derived SQLite state paths for backup/restore."""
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


def _print(payload: Any, *, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, default=str))
        return
    if isinstance(payload, dict):
        for key, value in payload.items():
            if isinstance(value, (list, dict)):
                print(f"{key}: {json.dumps(value, default=str)}")
            else:
                print(f"{key}: {value}")
    else:
        print(payload)


def _build_qdrant_store(config: Config) -> Any:
    """Build a connection-only QdrantStore for snapshot backup/restore."""
    from hippocampai.vector.qdrant_store import QdrantStore

    return QdrantStore(
        url=config.qdrant_url,
        api_key=config.qdrant_api_key,
        collection_facts=config.collection_facts,
        collection_prefs=config.collection_prefs,
        dimension=config.embed_dimension,
        hnsw_m=config.hnsw_m,
        ef_construction=config.ef_construction,
        ef_search=config.ef_search,
        ensure_collections=False,
    )


def _clear_configured_cache(config: Config) -> None:
    """Clear the configured durable cache backend after a restore/rollback."""
    from hippocampai.storage.local_store import create_memory_kv_store

    async def _run() -> None:
        store = await create_memory_kv_store(
            redis_url=config.redis_url,
            cache_ttl=config.redis_cache_ttl,
            max_connections=config.redis_max_connections,
            min_idle=config.redis_min_idle,
            backend=config.cache_backend,
            max_entries=config.local_cache_max_entries,
            max_bytes=config.local_cache_max_bytes,
        )
        try:
            await store.clear()
        finally:
            await store.close()

    asyncio.run(_run())


def _cache_invalidator(config: Config) -> Optional[Callable[[], Any]]:
    """Cache invalidation is attempted for local/Redis stores; errors fail closed."""
    backend = str(getattr(config, "cache_backend", "local") or "local").lower()
    if backend not in {"local", "auto", "redis"}:
        return None
    return lambda: _clear_configured_cache(config)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hippocampai-metadata",
        description="HippocampAI deployment profile and metadata administration",
    )
    parser.add_argument("--db-type", choices=["sqlite", "postgres"], default=None)
    parser.add_argument("--sqlite-path", default=None)
    parser.add_argument("--jobs-path", default=None)
    parser.add_argument("--json", action="store_true", dest="as_json")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("profile", help="Validate and print deployment profile")
    sub.add_parser("status", help="Show metadata schema migration status")

    migrate = sub.add_parser("migrate", help="Apply metadata schema migrations")
    migrate.add_argument("--target", default="head")
    migrate.add_argument("--dry-run", action="store_true")

    rollback = sub.add_parser("rollback", help="Roll back metadata migrations")
    rollback.add_argument("--target", default="base")
    rollback.add_argument("--allow-destructive", action="store_true")
    rollback.add_argument("--dry-run", action="store_true")

    backup = sub.add_parser("backup", help="Back up SQLite metadata databases")
    backup.add_argument("--output", required=True, help="New/empty backup directory")

    restore = sub.add_parser("restore", help="Restore a metadata backup directory")
    restore.add_argument("backup_dir")
    restore.add_argument("--force", action="store_true")

    migrate_sqlite = sub.add_parser(
        "migrate-to-sqlite",
        help="Export supported PostgreSQL metadata tables to standalone SQLite",
    )
    migrate_sqlite.add_argument("--sqlite-path", default=None, help="Destination SQLite path")
    migrate_sqlite.add_argument("--dry-run", action="store_true")
    migrate_sqlite.add_argument("--overwrite", action="store_true")

    backup_all = sub.add_parser(
        "backup-all",
        help="Create a coordinated multi-store backup (metadata + Qdrant snapshots + graph)",
    )
    backup_all.add_argument("--output", required=True, help="New/empty backup directory")
    backup_all.add_argument(
        "--collection",
        action="append",
        default=None,
        help="Collection to snapshot (repeatable; default: facts + prefs)",
    )

    restore_all = sub.add_parser(
        "restore-all",
        help="Staged, resumable and rollback-safe restore of a multi-store backup",
    )
    restore_all.add_argument("backup_dir")
    restore_all.add_argument("--force", action="store_true")
    restore_all.add_argument("--staging-dir", default=None)
    restore_all.add_argument("--no-auto-rollback", action="store_true")
    restore_all.add_argument("--resume", action="store_true")

    rollback_restore = sub.add_parser(
        "rollback-restore",
        help="Roll back a staged restore using persisted safety captures",
    )
    rollback_restore.add_argument("staging_dir")
    rollback_restore.add_argument("--force", action="store_true")

    cleanup = sub.add_parser("cleanup-backups", help="Prune expired/excess metadata backups")
    cleanup.add_argument("backup_root", help="Directory containing backup subdirectories")
    cleanup.add_argument("--max-backups", type=int, default=5)
    cleanup.add_argument("--older-than-days", type=int, default=None)
    cleanup.add_argument("--dry-run", action="store_true")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = _config(args)
        if args.command == "profile":
            report = validate_deployment_profile(config)
            _print(report.to_dict(), as_json=args.as_json)
            return 0 if report.valid else 1
        if args.command == "status":
            _print(migration_status(config), as_json=args.as_json)
            return 0
        if args.command == "migrate":
            _print(
                migrate_metadata(config, target=args.target, dry_run=args.dry_run),
                as_json=args.as_json,
            )
            return 0
        if args.command == "rollback":
            _print(
                rollback_metadata(
                    config,
                    target=args.target,
                    allow_destructive=args.allow_destructive,
                    dry_run=args.dry_run,
                ),
                as_json=args.as_json,
            )
            return 0
        if args.command == "backup":
            if config.db_type == "sqlite":
                result = backup_metadata(
                    config.sqlite_path,
                    config.jobs_sqlite_path,
                    args.output,
                    extra_sqlite=_derived_sqlite_paths(config),
                )
            else:
                result = backup_postgres_metadata(config, args.output)
            _print(result, as_json=args.as_json)
            return 0
        if args.command == "backup-all":
            qdrant_store = _build_qdrant_store(config)
            collections = args.collection or [config.collection_facts, config.collection_prefs]
            result = backup_all_stores(
                config,
                args.output,
                qdrant_store=qdrant_store,
                collections=collections,
                extra_sqlite=_derived_sqlite_paths(config),
            )
            _print(result, as_json=args.as_json)
            return 0
        if args.command == "restore-all":
            qdrant_store = _build_qdrant_store(config)
            result = restore_all_stores(
                args.backup_dir,
                config,
                qdrant_store=qdrant_store,
                force=args.force,
                extra_sqlite=_derived_sqlite_paths(config),
                staging_dir=args.staging_dir,
                auto_rollback=not args.no_auto_rollback,
                resume=args.resume,
                cache_invalidator=_cache_invalidator(config),
            )
            _print(result, as_json=args.as_json)
            return 0
        if args.command == "rollback-restore":
            qdrant_store = _build_qdrant_store(config)
            result = rollback_restore_staging(
                args.staging_dir,
                qdrant_store=qdrant_store,
                config=config,
                force=args.force,
                cache_invalidator=_cache_invalidator(config),
            )
            _print(result, as_json=args.as_json)
            return 0
        if args.command == "migrate-to-sqlite":
            if config.db_type != "postgres":
                print(
                    "ERROR: migrate-to-sqlite requires DB_TYPE=postgres as the source.",
                    file=sys.stderr,
                )
                return 2
            result = migrate_postgres_to_sqlite(
                config,
                target_path=args.sqlite_path or config.sqlite_path,
                dry_run=args.dry_run,
                overwrite=args.overwrite,
            )
            _print(result, as_json=args.as_json)
            return 0
        if args.command == "cleanup-backups":
            result = cleanup_metadata_backups(
                args.backup_root,
                max_backups=args.max_backups,
                older_than_days=args.older_than_days,
                dry_run=args.dry_run,
            )
            _print(result, as_json=args.as_json)
            return 0
        if args.command == "restore":
            if config.db_type == "sqlite":
                result = restore_metadata(
                    args.backup_dir,
                    config.sqlite_path,
                    config.jobs_sqlite_path,
                    force=args.force,
                    extra_sqlite=_derived_sqlite_paths(config),
                )
            else:
                result = restore_postgres_metadata(
                    args.backup_dir,
                    config,
                    force=args.force,
                )
            _print(result, as_json=args.as_json)
            return 0
        parser.error(f"Unknown command: {args.command}")
        return 2
    except (MetadataError, PortableMigrationError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
