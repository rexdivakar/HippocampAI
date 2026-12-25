"""Readiness check for the isolated core Compose services.

Do not log credentials or response bodies. The liveness route is intentionally
separate from this deployment-specific dependency probe.
"""

import asyncio
import os
import sys
from urllib.request import Request, urlopen

import asyncpg
import redis


def http_ready(url: str, headers: dict[str, str] | None = None) -> None:
    with urlopen(Request(url, headers=headers or {}), timeout=2) as response:
        if response.status != 200:
            raise RuntimeError("Unexpected readiness response")


async def postgres_ready() -> None:
    connection = await asyncpg.connect(
        host=os.environ["POSTGRES_HOST"],
        port=int(os.environ.get("POSTGRES_PORT", "5432")),
        database=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        timeout=2,
        command_timeout=2,
    )
    try:
        if await connection.fetchval("SELECT 1") != 1:
            raise RuntimeError("PostgreSQL query failed")
    finally:
        await connection.close(timeout=1)


def main() -> int:
    checks = (
        ("API", lambda: http_ready("http://127.0.0.1:8000/healthz")),
        (
            "Qdrant",
            lambda: http_ready(
                os.environ["QDRANT_URL"].rstrip("/") + "/collections",
                {"api-key": os.environ["QDRANT_API_KEY"]},
            ),
        ),
        ("Redis", redis_ready),
        ("PostgreSQL", lambda: asyncio.run(postgres_ready())),
    )
    for name, check in checks:
        try:
            check()
        except Exception:
            print(f"Not ready: {name}", file=sys.stderr)
            return 1
    return 0


def redis_ready() -> None:
    with redis.Redis.from_url(
        os.environ["REDIS_URL"], socket_connect_timeout=2, socket_timeout=2
    ) as client:
        if client.ping() is not True:
            raise RuntimeError("Redis ping failed")


if __name__ == "__main__":
    raise SystemExit(main())
