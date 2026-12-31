"""API key validation should only bcrypt-check keys whose stored prefix matches."""

from __future__ import annotations

import bcrypt
import pytest
import pytest_asyncio

from hippocampai.auth import auth_service as auth_module
from hippocampai.auth.auth_service import AuthService
from hippocampai.auth.db import create_db_pool
from hippocampai.auth.models import APIKeyCreate, UserCreate

pytestmark = pytest.mark.unit


@pytest_asyncio.fixture
async def auth_service(tmp_path):
    pool = await create_db_pool(db_type="sqlite", sqlite_path=str(tmp_path / "auth.db"))
    yield AuthService(pool)
    await pool.close()


@pytest.fixture
def checkpw_calls(monkeypatch):
    calls: list[bytes] = []
    real_checkpw = bcrypt.checkpw

    def counting_checkpw(password: bytes, hashed: bytes) -> bool:
        calls.append(hashed)
        return real_checkpw(password, hashed)

    monkeypatch.setattr(auth_module.bcrypt, "checkpw", counting_checkpw)
    return calls


async def _make_keys(service: AuthService, count: int) -> list[str]:
    user = await service.create_user(UserCreate(email="keys@example.com", password="password123"))
    keys = []
    for i in range(count):
        response = await service.create_api_key(user.id, APIKeyCreate(name=f"key {i}"))
        keys.append(response.secret_key)
    return keys


@pytest.mark.asyncio
async def test_valid_key_is_hashed_against_its_own_row_only(auth_service, checkpw_calls):
    keys = await _make_keys(auth_service, 6)

    validated = await auth_service.validate_api_key(keys[3])

    assert validated is not None
    # Before the fix every active key was bcrypt-checked until one matched.
    assert len(checkpw_calls) == 1


@pytest.mark.asyncio
async def test_unknown_key_costs_no_bcrypt_checks(auth_service, checkpw_calls):
    await _make_keys(auth_service, 6)

    assert await auth_service.validate_api_key("hc_live_notarealkeyatall") is None
    assert await auth_service.validate_api_key("") is None
    # Before the fix a wrong key cost one bcrypt check per active key.
    assert checkpw_calls == []


@pytest.mark.asyncio
async def test_every_key_still_validates_to_its_own_id(auth_service):
    user = await auth_service.create_user(
        UserCreate(email="many@example.com", password="password123")
    )
    responses = [
        await auth_service.create_api_key(user.id, APIKeyCreate(name=f"key {i}")) for i in range(4)
    ]

    for response in responses:
        validated = await auth_service.validate_api_key(response.secret_key)
        assert validated is not None
        assert str(validated["api_key_id"]) == str(response.api_key.id)


@pytest.mark.asyncio
async def test_key_with_short_stored_prefix_still_validates(auth_service):
    user = await auth_service.create_user(
        UserCreate(email="legacy@example.com", password="password123")
    )
    full_key = "hc_live_handmadekey0123456789"
    key_hash = bcrypt.hashpw(full_key.encode(), bcrypt.gensalt()).decode()
    async with auth_service.db_pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO api_keys (id, user_id, key_prefix, key_hash, name, scopes) "
            "VALUES ($1, $2, $3, $4, $5, $6)",
            "11111111-1111-1111-1111-111111111111",
            str(user.id),
            "hc_live",
            key_hash,
            "legacy",
            '["memories:read"]',
        )

    validated = await auth_service.validate_api_key(full_key)

    assert validated is not None
    assert validated["user_id"] == str(user.id)
    assert await auth_service.validate_api_key("hc_live_handmadekeyWRONG") is None


@pytest.mark.asyncio
async def test_key_with_longer_stored_prefix_still_validates(auth_service, checkpw_calls):
    user = await auth_service.create_user(
        UserCreate(email="longer@example.com", password="password123")
    )
    full_key = "hc_live_longerprefix0123456789"
    key_hash = bcrypt.hashpw(full_key.encode(), bcrypt.gensalt()).decode()
    async with auth_service.db_pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO api_keys (id, user_id, key_prefix, key_hash, name, scopes) "
            "VALUES ($1, $2, $3, $4, $5, $6)",
            "22222222-2222-2222-2222-222222222222",
            str(user.id),
            full_key[:20],
            key_hash,
            "longer prefix",
            '["memories:read"]',
        )

    validated = await auth_service.validate_api_key(full_key)

    assert validated is not None
    assert validated["user_id"] == str(user.id)
    assert len(checkpw_calls) == 1
