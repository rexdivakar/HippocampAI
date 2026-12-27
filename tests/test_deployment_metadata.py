"""Tests for deployment profiles, metadata migrations and backup/restore."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from hippocampai.config import Config
from hippocampai.deployment import (
    BackupError,
    MigrationError,
    RestoreError,
    backup_metadata,
    migrate_metadata,
    migration_status,
    restore_metadata,
    rollback_metadata,
    validate_deployment_profile,
)
from hippocampai.deployment import cli as deployment_cli
from hippocampai.jobs.queue import SQLiteJobQueue

pytestmark = pytest.mark.unit


def _cfg(**overrides):
    defaults = {
        "deployment_profile": "auto",
        "db_type": "sqlite",
        "sqlite_path": "data/hippocampai_auth.db",
        "cache_backend": "auto",
        "jobs_backend": "sqlite",
        "jobs_sqlite_path": "data/hippocampai_jobs.db",
        "postgres_password": "strong-password",
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class TestDeploymentProfiles:
    def test_auto_default_resolves_standalone(self, monkeypatch):
        for var in (
            "DEPLOYMENT_PROFILE",
            "DB_TYPE",
            "CACHE_BACKEND",
            "JOBS_BACKEND",
            "POSTGRES_PASSWORD",
        ):
            monkeypatch.delenv(var, raising=False)
        config = Config(_env_file=None)
        report = validate_deployment_profile(config)
        assert report.requested == "auto"
        assert report.resolved == "standalone"
        assert report.valid is True

    def test_config_parses_deployment_profile_env(self, monkeypatch):
        monkeypatch.setenv("DEPLOYMENT_PROFILE", "distributed")
        monkeypatch.setenv("DB_TYPE", "postgres")
        monkeypatch.setenv("CACHE_BACKEND", "redis")
        monkeypatch.setenv("POSTGRES_PASSWORD", "strong-password")
        config = Config(_env_file=None)
        assert config.deployment_profile == "distributed"
        report = validate_deployment_profile(config)
        assert report.valid is True

    def test_embedded_rejected_for_api(self):
        report = validate_deployment_profile(_cfg(deployment_profile="embedded"))
        assert report.valid is False
        assert any("library-only" in error for error in report.errors)
        assert validate_deployment_profile(
            _cfg(deployment_profile="embedded"), api_server=False
        ).valid

    def test_standalone_requires_sqlite_and_warns_on_redis(self):
        bad = validate_deployment_profile(_cfg(deployment_profile="standalone", db_type="postgres"))
        assert any("DB_TYPE=sqlite" in error for error in bad.errors)
        warn = validate_deployment_profile(
            _cfg(deployment_profile="standalone", cache_backend="redis")
        )
        assert warn.valid
        assert any("Redis required" in w for w in warn.warnings)

    def test_distributed_requires_postgres_and_rejects_local_cache(self):
        bad = validate_deployment_profile(
            _cfg(deployment_profile="distributed", cache_backend="local")
        )
        assert any("DB_TYPE=postgres" in error for error in bad.errors)
        assert any("CACHE_BACKEND=local" in error for error in bad.errors)

        report = validate_deployment_profile(
            _cfg(
                deployment_profile="distributed",
                db_type="postgres",
                cache_backend="auto",
                jobs_backend="sqlite",
                postgres_password="hippocampai_secret",
            )
        )
        assert not report.valid
        assert any("CACHE_BACKEND=auto" in w for w in report.warnings)
        assert any("single-process" in w for w in report.warnings)
        assert any("default PostgreSQL password" in e for e in report.errors)

    def test_auto_postgres_resolves_distributed_with_warnings(self):
        report = validate_deployment_profile(
            _cfg(db_type="postgres", cache_backend="auto", postgres_password="strong")
        )
        assert report.requested == "auto"
        assert report.resolved == "distributed"
        assert report.valid
        assert report.warnings

    def test_invalid_profile_name_rejected(self):
        report = validate_deployment_profile(_cfg(deployment_profile="kubernetes"))
        assert not report.valid
        assert "Unsupported DEPLOYMENT_PROFILE" in report.errors[0]


class TestMetadataMigrations:
    def test_fresh_upgrade_status_and_idempotency(self, tmp_path):
        db_path = tmp_path / "auth.db"
        config = _cfg(sqlite_path=str(db_path))
        assert migration_status(config)["initialized"] is False
        dry = migrate_metadata(config, dry_run=True)
        assert dry["would_apply"] == ["0001", "0002", "0003", "0004", "0005"]
        assert not db_path.exists()

        applied = migrate_metadata(config)
        assert applied["applied_now"] == ["0001", "0002", "0003", "0004", "0005"]
        assert applied["adopted_existing"] is False
        assert applied["current"] == "0005"
        assert applied["initialized"] is True
        assert applied["integrity"] == "ok"
        assert applied["missing_objects"] == []

        again = migrate_metadata(config)
        assert again["applied_now"] == []
        assert again["current"] == "0005"

        status = migration_status(config)
        assert status["applied"] == ["0001", "0002", "0003", "0004", "0005"]
        assert status["pending"] == []

    def test_existing_phase3_database_is_adopted_without_data_loss(self, tmp_path):
        db_path = tmp_path / "existing.db"
        schema = (
            Path(__file__).resolve().parents[1]
            / "src"
            / "hippocampai"
            / "auth"
            / "schema_sqlite.sql"
        ).read_text(encoding="utf-8")
        conn = sqlite3.connect(db_path)
        conn.executescript(schema)
        conn.execute(
            "INSERT INTO users (id, email, hashed_password, tier, is_admin) VALUES (?, ?, ?, ?, ?)",
            (str(uuid4()), "existing@example.com", "hash", "free", 0),
        )
        conn.commit()
        conn.close()

        result = migrate_metadata(_cfg(sqlite_path=str(db_path)))
        assert result["adopted_existing"] is True
        assert result["applied_now"] == ["0001", "0002", "0003", "0004", "0005"]
        conn = sqlite3.connect(db_path)
        try:
            row = conn.execute("SELECT email FROM users").fetchone()
            assert row[0] == "existing@example.com"
        finally:
            conn.close()

    def test_partial_existing_database_refused(self, tmp_path):
        db_path = tmp_path / "partial.db"
        conn = sqlite3.connect(db_path)
        conn.execute(
            "CREATE TABLE users (id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, "
            "hashed_password TEXT NOT NULL, tier TEXT, is_admin INTEGER)"
        )
        conn.commit()
        conn.close()
        with pytest.raises(MigrationError, match="missing baseline objects"):
            migrate_metadata(_cfg(sqlite_path=str(db_path)))
        with pytest.raises(MigrationError, match="missing baseline objects"):
            migrate_metadata(_cfg(sqlite_path=str(db_path)), dry_run=True)

    def test_rollback_requires_destructive_opt_in_and_restores_base(self, tmp_path):
        db_path = tmp_path / "auth.db"
        config = _cfg(sqlite_path=str(db_path))
        migrate_metadata(config)

        with pytest.raises(MigrationError, match="destructive"):
            rollback_metadata(config)

        plan = rollback_metadata(config, allow_destructive=True, dry_run=True)
        assert plan["would_rollback"] == ["0005", "0004", "0003", "0002", "0001"]
        assert migration_status(config)["current"] == "0005"

        rolled = rollback_metadata(config, allow_destructive=True)
        assert rolled["rolled_back"] == ["0005", "0004", "0003", "0002", "0001"]
        status = migration_status(config)
        assert status["applied"] == []
        assert status["current"] is None
        assert status["initialized"] is False
        assert "table:users" in status["missing_objects"]

    def test_metadata_functions_accept_db_type_override(self, tmp_path):
        db_path = tmp_path / "override.db"
        config = _cfg(db_type="sqlite", sqlite_path=str(db_path))
        result = migrate_metadata(config)
        assert result["dialect"] == "sqlite"
        assert Path(db_path).exists()


class TestMetadataBackupRestore:
    def _seed_databases(self, tmp_path):
        auth_path = tmp_path / "auth.db"
        jobs_path = tmp_path / "jobs.db"
        auth_config = _cfg(sqlite_path=str(auth_path), jobs_sqlite_path=str(jobs_path))
        migrate_metadata(auth_config)

        conn = sqlite3.connect(auth_path)
        conn.execute(
            "INSERT INTO users (id, email, hashed_password, tier, is_admin) VALUES (?, ?, ?, ?, ?)",
            (str(uuid4()), "backup@example.com", "hash", "free", 0),
        )
        conn.commit()
        conn.close()

        async def enqueue_job():
            queue = SQLiteJobQueue(str(jobs_path))
            await queue.connect()
            try:
                job = await queue.enqueue("expire_memories", {"k": "v"})
                return job.id
            finally:
                await queue.close()

        job_id = asyncio.run(enqueue_job())
        return auth_path, jobs_path, job_id

    def test_backup_manifest_and_restore_force_with_pre_restore_copy(self, tmp_path):
        auth_path, jobs_path, job_id = self._seed_databases(tmp_path)
        backup_dir = tmp_path / "backup"

        manifest = backup_metadata(auth_path, jobs_path, backup_dir)
        assert manifest["kind"] == "hippocampai-metadata-backup"
        assert manifest["format"] == 1
        files = {entry["kind"]: entry for entry in manifest["files"]}
        assert files["auth"]["schema_version"] == "0005"
        assert files["jobs"]["kind"] == "jobs"
        assert len(files["auth"]["sha256"]) == 64
        assert (backup_dir / "manifest.json").exists()

        with pytest.raises(BackupError, match="not empty"):
            backup_metadata(auth_path, jobs_path, backup_dir)

        # Mutate both databases after backup.
        conn = sqlite3.connect(auth_path)
        conn.execute("DELETE FROM users")
        conn.commit()
        conn.close()
        conn = sqlite3.connect(jobs_path)
        conn.execute("DELETE FROM background_jobs")
        conn.commit()
        conn.close()

        with pytest.raises(RestoreError, match="without force"):
            restore_metadata(backup_dir, auth_path, jobs_path)

        result = restore_metadata(backup_dir, auth_path, jobs_path, force=True)
        assert {entry["kind"] for entry in result["restored"]} == {"auth", "jobs"}
        assert len(result["pre_restore_backups"]) == 2
        assert all(Path(path).exists() for path in result["pre_restore_backups"])

        conn = sqlite3.connect(auth_path)
        try:
            emails = [row[0] for row in conn.execute("SELECT email FROM users")]
        finally:
            conn.close()
        assert emails == ["backup@example.com"]

        conn = sqlite3.connect(jobs_path)
        try:
            job = conn.execute(
                "SELECT id, job_type FROM background_jobs WHERE id = ?", (job_id,)
            ).fetchone()
        finally:
            conn.close()
        assert job == (job_id, "expire_memories")

    def test_restore_rejects_corrupt_backup_and_unsafe_manifest(self, tmp_path):
        auth_path, _, _ = self._seed_databases(tmp_path)
        backup_dir = tmp_path / "backup"
        backup_metadata(auth_path, None, backup_dir)

        auth_file = backup_dir / "auth.db"
        auth_file.write_bytes(b"corrupt")
        with pytest.raises(RestoreError, match="Checksum mismatch"):
            restore_metadata(backup_dir, auth_path, None, force=True)

        manifest_path = backup_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files"][0]["file"] = "../escape.db"
        manifest_path.write_text(json.dumps(manifest))
        with pytest.raises(RestoreError, match="Unsafe backup filename"):
            restore_metadata(backup_dir, auth_path, None, force=True)


class TestDeploymentCLI:
    def test_profile_migrate_status_backup_restore_cli(self, tmp_path, monkeypatch, capsys):
        auth_path = tmp_path / "cli_auth.db"
        jobs_path = tmp_path / "cli_jobs.db"
        backup_dir = tmp_path / "cli_backup"
        monkeypatch.setenv("DEPLOYMENT_PROFILE", "standalone")
        monkeypatch.setenv("DB_TYPE", "sqlite")
        monkeypatch.setenv("SQLITE_PATH", str(auth_path))
        monkeypatch.setenv("JOBS_SQLITE_PATH", str(jobs_path))
        monkeypatch.setenv("CACHE_BACKEND", "local")
        monkeypatch.setenv("JOBS_BACKEND", "sqlite")

        assert deployment_cli.main(["--json", "profile"]) == 0
        profile = json.loads(capsys.readouterr().out)
        assert profile["resolved"] == "standalone"
        assert profile["valid"] is True

        assert deployment_cli.main(["--sqlite-path", str(auth_path), "--json", "migrate"]) == 0
        migrated = json.loads(capsys.readouterr().out)
        assert migrated["current"] == "0005"

        assert deployment_cli.main(["--sqlite-path", str(auth_path), "--json", "status"]) == 0
        status = json.loads(capsys.readouterr().out)
        assert status["initialized"] is True

        assert (
            deployment_cli.main(
                [
                    "--sqlite-path",
                    str(auth_path),
                    "--jobs-path",
                    str(jobs_path),
                    "--json",
                    "backup",
                    "--output",
                    str(backup_dir),
                ]
            )
            == 0
        )
        backup = json.loads(capsys.readouterr().out)
        assert Path(backup["manifest"]).exists()

        auth_path.unlink()
        assert (
            deployment_cli.main(
                [
                    "--sqlite-path",
                    str(auth_path),
                    "--jobs-path",
                    str(jobs_path),
                    "--json",
                    "restore",
                    str(backup_dir),
                ]
            )
            == 0
        )
        restored = json.loads(capsys.readouterr().out)
        assert restored["restored"][0]["kind"] == "auth"
        assert auth_path.exists()

    def test_cli_refuses_unsafe_rollback_without_flag(self, tmp_path, monkeypatch, capsys):
        auth_path = tmp_path / "rollback.db"
        monkeypatch.setenv("DB_TYPE", "sqlite")
        deployment_cli.main(["--sqlite-path", str(auth_path), "migrate"])
        capsys.readouterr()
        assert deployment_cli.main(["--sqlite-path", str(auth_path), "rollback"]) == 1
        assert "destructive" in capsys.readouterr().err
