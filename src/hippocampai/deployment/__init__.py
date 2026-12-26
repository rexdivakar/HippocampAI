"""Deployment profile validation and metadata operations."""

from hippocampai.deployment.metadata import (
    BackupError,
    MetadataError,
    MigrationError,
    RestoreError,
    backup_metadata,
    cleanup_metadata_backups,
    migrate_metadata,
    migration_status,
    restore_metadata,
    rollback_metadata,
)
from hippocampai.deployment.profiles import (
    ProfileReport,
    resolve_deployment_profile,
    validate_deployment_profile,
)

__all__ = [
    "BackupError",
    "MetadataError",
    "MigrationError",
    "ProfileReport",
    "RestoreError",
    "backup_metadata",
    "cleanup_metadata_backups",
    "migrate_metadata",
    "migration_status",
    "resolve_deployment_profile",
    "restore_metadata",
    "rollback_metadata",
    "validate_deployment_profile",
]
