"""Regression tests for admin bootstrap and operational helper scripts."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]


def test_init_admin_sqlite_does_not_require_postgres_password(tmp_path):
    db_path = tmp_path / "auth.sqlite"
    env = {key: value for key, value in os.environ.items() if key != "POSTGRES_PASSWORD"}
    env.update(
        {
            "DB_TYPE": "sqlite",
            "SQLITE_PATH": str(db_path),
            "ADMIN_PASSWORD": "a-very-strong-password-123",
        }
    )
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "init_admin.py")],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "Admin user created" in result.stdout

    connection = sqlite3.connect(db_path)
    try:
        row = connection.execute(
            "SELECT email, is_admin, tier FROM users WHERE email = 'admin@hippocampai.com'"
        ).fetchone()
        assert row == ("admin@hippocampai.com", 1, "admin")
    finally:
        connection.close()

    second = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "init_admin.py")],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert second.returncode == 0
    assert "Admin user already exists" in second.stdout


def test_helper_docs_do_not_advertise_default_credentials():
    checked = [
        ROOT / "docs" / "SAAS_GUIDE.md",
        ROOT / "docs" / "CELERY_GUIDE.md",
        ROOT / "scripts" / "init_postgres.sh",
        ROOT / "scripts" / "verify_postgres.sh",
        ROOT / "scripts" / "verify_postgres_docker.sh",
        ROOT / "scripts" / "e2e_test.py",
    ]
    for path in checked:
        text = path.read_text(encoding="utf-8")
        assert "admin123" not in text, path
        assert "changeme_in_production" not in text, path
        assert "FLOWER_PASSWORD=admin" not in text, path

    saas = (ROOT / "docs" / "SAAS_GUIDE.md").read_text(encoding="utf-8")
    assert "scripts/init_admin.py" in saas
    assert "No default admin account" in saas
