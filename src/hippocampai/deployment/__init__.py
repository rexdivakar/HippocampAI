"""Deployment profile validation and metadata operations."""

from hippocampai.deployment.metadata import (
    BackupError,
    MetadataError,
    MigrationError,
    RestoreError,
    backup_metadata,
    backup_postgres_metadata,
    cleanup_metadata_backups,
    migrate_metadata,
    migration_status,
    restore_metadata,
    restore_postgres_metadata,
    rollback_metadata,
)
from hippocampai.deployment.portable_migration import migrate_postgres_to_sqlite
from hippocampai.deployment.profiles import (
    ProfileReport,
    resolve_deployment_profile,
    validate_deployment_profile,
)
from hippocampai.deployment.store_backup import (
    backup_all_stores,
    resolve_derived_sqlite_paths,
    restore_all_stores,
    rollback_restore_staging,
)

__all__ = [
    "BackupError",
    "MetadataError",
    "MigrationError",
    "ProfileReport",
    "RestoreError",
    "backup_all_stores",
    "backup_metadata",
    "backup_postgres_metadata",
    "cleanup_metadata_backups",
    "migrate_metadata",
    "migrate_postgres_to_sqlite",
    "migration_status",
    "resolve_deployment_profile",
    "resolve_derived_sqlite_paths",
    "restore_all_stores",
    "rollback_restore_staging",
    "restore_metadata",
    "restore_postgres_metadata",
    "rollback_metadata",
    "validate_deployment_profile",
]
