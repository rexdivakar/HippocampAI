# Legacy Alembic compatibility migrations (deprecated)

These files are retained for contributor history only. New deployments must use
the supported metadata migration runner:

```bash
hippocampai-metadata --json migrate --dry-run
hippocampai-metadata --json migrate
hippocampai-metadata --json status
```

The supported runner covers SQLite and PostgreSQL metadata migrations, adopt/
rollback safety and backups without SQLAlchemy/Alembic. The Alembic revision
here is not kept in lockstep with the `hippocampai-metadata` schema history and
should not be used as the source of truth for new environments. Live PostgreSQL
validation of the supported runner remains an external deployment check.
