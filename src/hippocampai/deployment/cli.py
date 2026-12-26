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
import json
import sys
from typing import Any, Optional, Sequence

from hippocampai.config import Config
from hippocampai.deployment.metadata import (
    MetadataError,
    backup_metadata,
    cleanup_metadata_backups,
    migrate_metadata,
    migration_status,
    restore_metadata,
    rollback_metadata,
)
from hippocampai.deployment.profiles import validate_deployment_profile


def _config(args: argparse.Namespace) -> Config:
    config = Config()
    if getattr(args, "sqlite_path", None):
        config.sqlite_path = args.sqlite_path
    if getattr(args, "jobs_path", None):
        config.jobs_sqlite_path = args.jobs_path
    if getattr(args, "db_type", None):
        config.db_type = args.db_type
    return config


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
            if config.db_type != "sqlite":
                print(
                    "ERROR: SQLite metadata backup requires DB_TYPE=sqlite. "
                    "For PostgreSQL use pg_dump or WAL archiving.",
                    file=sys.stderr,
                )
                return 2
            result = backup_metadata(
                config.sqlite_path,
                config.jobs_sqlite_path,
                args.output,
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
            if config.db_type != "sqlite":
                print(
                    "ERROR: SQLite metadata restore requires DB_TYPE=sqlite.",
                    file=sys.stderr,
                )
                return 2
            result = restore_metadata(
                args.backup_dir,
                config.sqlite_path,
                config.jobs_sqlite_path,
                force=args.force,
            )
            _print(result, as_json=args.as_json)
            return 0
        parser.error(f"Unknown command: {args.command}")
        return 2
    except MetadataError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
