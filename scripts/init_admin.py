#!/usr/bin/env python3
"""Create the initial admin user for SQLite or PostgreSQL metadata storage.

Reads credentials from environment variables, generates a bcrypt hash, and
inserts the admin user (email defaults to admin@hippocampai.com).

Required env vars:
    ADMIN_PASSWORD   Plain-text password for the admin user (min 12 chars)

Optional env vars:
    DB_TYPE           sqlite (default) or postgres
    SQLITE_PATH       Path to the SQLite metadata DB (default: data/hippocampai_auth.db)
    POSTGRES_HOST     (default: localhost)
    POSTGRES_PORT     (default: 5432)
    POSTGRES_DB       (default: hippocampai)
    POSTGRES_USER     (default: hippocampai)
    POSTGRES_PASSWORD (required for PostgreSQL mode)
    ADMIN_EMAIL       (default: admin@hippocampai.com)

Usage:
    ADMIN_PASSWORD=<strong-password> python scripts/init_admin.py
"""

import asyncio
import os
import sys
from pathlib import Path
from uuid import uuid4

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))


async def main() -> None:
    try:
        import bcrypt
    except ImportError as exc:
        print(f"ERROR: missing dependency {exc}")
        print("Install with: pip install 'hippocampai[saas]'")
        sys.exit(1)

    password = os.environ.get("ADMIN_PASSWORD", "").strip()
    if not password:
        print("ERROR: ADMIN_PASSWORD env var is required and must not be empty.")
        sys.exit(1)
    if len(password) < 12:
        print("ERROR: ADMIN_PASSWORD must be at least 12 characters.")
        sys.exit(1)

    admin_email = os.environ.get("ADMIN_EMAIL", "admin@hippocampai.com").strip()

    from hippocampai.auth.db import create_db_pool

    db_type = os.environ.get("DB_TYPE", "sqlite").strip().lower()
    pg_password = os.environ.get("POSTGRES_PASSWORD")
    if db_type == "postgres" and not pg_password:
        print("ERROR: POSTGRES_PASSWORD is required when DB_TYPE=postgres.")
        sys.exit(1)
    hashed: str = bcrypt.hashpw(password.encode(), bcrypt.gensalt(12)).decode()

    try:
        pool = await create_db_pool(
            db_type=db_type,
            pg_host=os.environ.get("POSTGRES_HOST", "localhost"),
            pg_port=int(os.environ.get("POSTGRES_PORT", "5432")),
            pg_database=os.environ.get("POSTGRES_DB", "hippocampai"),
            pg_user=os.environ.get("POSTGRES_USER", "hippocampai"),
            pg_password=pg_password,
            sqlite_path=os.environ.get("SQLITE_PATH", "data/hippocampai_auth.db"),
        )
    except Exception as exc:
        print(f"ERROR: could not initialize database metadata backend: {exc}")
        sys.exit(1)

    try:
        async with pool.acquire() as conn:
            existing = await conn.fetchrow(
                "SELECT id, email FROM users WHERE email = $1", admin_email
            )
            if existing is None and admin_email != "admin@hippocampai.com":
                legacy = await conn.fetchrow(
                    "SELECT id FROM users WHERE email = $1", "admin@hippocampai.com"
                )
                if legacy is not None:
                    await conn.execute(
                        "UPDATE users SET email = $1 WHERE id = $2", admin_email, legacy["id"]
                    )
                    existing = {"id": legacy["id"], "email": admin_email}

            if existing is None:
                await conn.fetchrow(
                    """
                    INSERT INTO users (
                        id, email, hashed_password, full_name, tier,
                        is_admin, is_active, email_verified
                    )
                    VALUES ($1, $2, $3, 'System Administrator', 'admin', $4, $5, $6)
                    RETURNING id
                    """,
                    uuid4(),
                    admin_email,
                    hashed,
                    True,
                    True,
                    True,
                )
                print(f"Admin user created: {admin_email}")
            else:
                print(f"Admin user already exists: {existing['email']}")
    except Exception as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
