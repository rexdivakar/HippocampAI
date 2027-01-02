"""Entities and relationships sent to /v1/intelligence stay with the caller."""

from typing import Any, Optional

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from hippocampai.api import intelligence_routes as routes

SECRET_TEXT = "Alice Johnson works at Initech and her email is alice@initech.example"


def _client(
    user_id: Optional[str], scopes: tuple[str, ...] = ("memories:read", "memories:write")
) -> TestClient:
    app = FastAPI()

    @app.middleware("http")
    async def fake_auth(request: Request, call_next: Any) -> Any:
        if user_id is not None:
            request.state.is_local_mode = False
            request.state.user_id = user_id
            request.state.scopes = list(scopes)
        return await call_next(request)

    app.include_router(routes.router)
    return TestClient(app)


@pytest.fixture(autouse=True)
def fresh_stores(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("USER_AUTH_ENABLED", raising=False)
    monkeypatch.setattr(routes, "_tenant_stores", type(routes._tenant_stores)())
    local = routes._EntityStores()
    monkeypatch.setattr(routes, "_local_stores", local)


def _extract(client: TestClient, text: str = SECRET_TEXT) -> list[dict[str, Any]]:
    resp = client.post(
        "/v1/intelligence/entities:extract",
        json={"text": text, "context": {"memory_id": "m-1"}},
    )
    assert resp.status_code == 200, resp.text
    entities: list[dict[str, Any]] = resp.json()["entities"]
    assert entities
    return entities


def _entity_id(entities: list[dict[str, Any]], needle: str) -> str:
    for entity in entities:
        if needle.lower() in entity["text"].lower():
            return str(entity["entity_id"])
    raise AssertionError(f"no entity matching {needle!r} in {entities}")


def test_other_user_cannot_search_entities() -> None:
    _extract(_client("alice"))

    resp = _client("bob").post("/v1/intelligence/entities:search", json={"query": "alice"})

    assert resp.status_code == 200
    assert resp.json()["count"] == 0
    assert "alice@initech" not in resp.text


def test_owner_can_still_search_entities() -> None:
    _extract(_client("alice"))

    resp = _client("alice").post("/v1/intelligence/entities:search", json={"query": "alice"})

    assert resp.status_code == 200
    assert resp.json()["count"] >= 1


def test_other_user_cannot_read_entity_profile() -> None:
    entity_id = _entity_id(_extract(_client("alice")), "alice@initech")

    bob = _client("bob").get(f"/v1/intelligence/entities/{entity_id}")
    alice = _client("alice").get(f"/v1/intelligence/entities/{entity_id}")

    assert bob.status_code == 404
    assert alice.status_code == 200
    # The owner still gets the mention with its source snippet and context.
    mentions = alice.json()["entity"]["mentions"]
    assert mentions[0]["context"] == {"memory_id": "m-1"}
    assert "Initech" in mentions[0]["source"]


def test_extract_statistics_only_count_the_callers_entities() -> None:
    _extract(_client("alice"))

    resp = _client("bob").post(
        "/v1/intelligence/entities:extract", json={"text": "Bob visited Paris"}
    )

    assert resp.status_code == 200
    stats = resp.json()["statistics"]
    assert stats["total_entities"] == len(routes._tenant_stores["bob"].recognizer.entities)
    assert "initech" not in resp.text.lower()
    assert "alice" not in resp.text.lower()


def test_relationship_network_is_per_user() -> None:
    text = "Alice Johnson works at Initech. Alice Johnson knows Bob Smith."
    resp = _client("alice").post("/v1/intelligence/relationships:analyze", json={"text": text})
    assert resp.status_code == 200, resp.text
    assert routes._tenant_stores["alice"].mapper.relationships
    alice_network = _client("alice").get("/v1/intelligence/relationships:network")
    assert "initech" in alice_network.text.lower()

    bob_network = _client("bob").get("/v1/intelligence/relationships:network")

    assert bob_network.status_code == 200
    assert "initech" not in bob_network.text.lower()
    assert "bob" not in routes._tenant_stores


def test_other_user_cannot_read_entity_relationships() -> None:
    text = "Alice Johnson works at Initech."
    _client("alice").post("/v1/intelligence/relationships:analyze", json={"text": text})
    rels = routes._tenant_stores["alice"].mapper.relationships
    assert rels
    from_id = next(iter(rels))[0]

    bob = _client("bob").get(f"/v1/intelligence/relationships/{from_id}")
    alice = _client("alice").get(f"/v1/intelligence/relationships/{from_id}")

    assert bob.json()["count"] == 0
    assert alice.json()["count"] >= 1


def test_local_mode_keeps_one_shared_store() -> None:
    _extract(_client(None))

    resp = _client(None).post("/v1/intelligence/entities:search", json={"query": "alice"})

    assert resp.json()["count"] >= 1
    assert not routes._tenant_stores


def test_authenticated_user_does_not_see_local_mode_entities() -> None:
    _extract(_client(None))

    resp = _client("bob").post("/v1/intelligence/entities:search", json={"query": "alice"})

    assert resp.json()["count"] == 0


def test_read_only_key_cannot_add_entities_or_relationships() -> None:
    reader = _client("alice", scopes=("memories:read",))

    extract = reader.post("/v1/intelligence/entities:extract", json={"text": SECRET_TEXT})
    analyze = reader.post("/v1/intelligence/relationships:analyze", json={"text": SECRET_TEXT})

    assert extract.status_code == 403
    assert analyze.status_code == 403
    assert "alice" not in routes._tenant_stores or not (
        routes._tenant_stores["alice"].recognizer.entities
    )


def test_read_only_key_can_still_read_its_own_entities() -> None:
    _extract(_client("alice"))
    reader = _client("alice", scopes=("memories:read",))

    search = reader.post("/v1/intelligence/entities:search", json={"query": "alice"})
    network = reader.get("/v1/intelligence/relationships:network")

    assert search.status_code == 200
    assert search.json()["count"] >= 1
    assert network.status_code == 200


def test_cap_refuses_a_new_user_instead_of_dropping_another(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(routes, "MAX_TENANT_STORES", 1)
    _extract(_client("alice"))

    with caplog.at_level("WARNING", logger=routes.logger.name):
        resp = _client("bob").post("/v1/intelligence/entities:extract", json={"text": SECRET_TEXT})

    assert resp.status_code == 503
    assert list(routes._tenant_stores) == ["alice"]
    assert "HIPPOCAMPAI_INTELLIGENCE_MAX_TENANT_STORES" in caplog.text
    # alice's data is still there and she can keep writing.
    search = _client("alice").post("/v1/intelligence/entities:search", json={"query": "alice"})
    assert search.json()["count"] >= 1
    _extract(_client("alice"), "Bob Smith joined Initech")


def test_cap_keeps_idempotency_records_of_existing_users(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(routes, "MAX_TENANT_STORES", 1)
    alice = _client("alice")
    headers = {"Idempotency-Key": "req-1"}
    first = alice.post(
        "/v1/intelligence/entities:extract", json={"text": SECRET_TEXT}, headers=headers
    )
    _client("bob").post("/v1/intelligence/entities:extract", json={"text": SECRET_TEXT})

    retry = alice.post(
        "/v1/intelligence/entities:extract", json={"text": SECRET_TEXT}, headers=headers
    )

    assert retry.status_code == 200
    assert retry.json() == first.json()
    assert _mention_counts("alice") == [1] * len(_mention_counts("alice"))


def test_reads_by_a_user_without_stores_do_not_take_a_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(routes, "MAX_TENANT_STORES", 1)
    _extract(_client("alice"))

    for user in ("u1", "u2", "u3"):
        network = _client(user).get("/v1/intelligence/relationships:network")
        search = _client(user).post("/v1/intelligence/entities:search", json={"query": "alice"})
        assert network.status_code == 200
        assert search.status_code == 200
        assert search.json()["count"] == 0

    assert list(routes._tenant_stores) == ["alice"]


@pytest.mark.parametrize("raw", ["-1", "ten", "1.5"])
def test_invalid_cap_is_rejected(raw: str) -> None:
    with pytest.raises(ValueError, match="HIPPOCAMPAI_INTELLIGENCE_MAX_TENANT_STORES"):
        routes._max_tenant_stores(raw)


@pytest.mark.parametrize(("raw", "expected"), [(None, 0), ("", 0), (" 0 ", 0), ("25", 25)])
def test_valid_cap_is_parsed(raw: Optional[str], expected: int) -> None:
    assert routes._max_tenant_stores(raw) == expected


def test_missing_auth_is_refused_when_auth_is_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("USER_AUTH_ENABLED", "true")
    anonymous = _client(None)

    extract = anonymous.post("/v1/intelligence/entities:extract", json={"text": SECRET_TEXT})
    network = anonymous.get("/v1/intelligence/relationships:network")

    assert extract.status_code == 401
    assert network.status_code == 401
    assert not routes._tenant_stores
    assert not routes._local_stores.recognizer.entities


def test_stores_are_kept_for_every_user_by_default() -> None:
    assert routes.MAX_TENANT_STORES == 0
    for n in range(5):
        _extract(_client(f"u{n}"))

    assert len(routes._tenant_stores) == 5


def _mention_counts(user: str) -> list[int]:
    entities = routes._tenant_stores[user].recognizer.entities
    return sorted(profile.mention_count for profile in entities.values())


def test_retry_with_same_idempotency_key_adds_entities_once() -> None:
    client = _client("alice")
    headers = {"Idempotency-Key": "req-1"}
    body = {"text": SECRET_TEXT}

    first = client.post("/v1/intelligence/entities:extract", json=body, headers=headers)
    counts_after_first = _mention_counts("alice")
    second = client.post("/v1/intelligence/entities:extract", json=body, headers=headers)

    assert first.status_code == second.status_code == 200
    assert second.json() == first.json()
    assert _mention_counts("alice") == counts_after_first
    assert set(counts_after_first) == {1}


def test_retry_with_same_idempotency_key_adds_relationships_once() -> None:
    client = _client("alice")
    headers = {"Idempotency-Key": "rel-1"}
    body = {"text": "Alice Johnson works at Initech. Alice Johnson knows Bob Smith."}

    first = client.post("/v1/intelligence/relationships:analyze", json=body, headers=headers)
    mapper = routes._tenant_stores["alice"].mapper
    assert mapper.relationships
    before = {key: rel.co_occurrence_count for key, rel in mapper.relationships.items()}
    second = client.post("/v1/intelligence/relationships:analyze", json=body, headers=headers)

    assert second.status_code == 200
    assert second.json() == first.json()
    after = {key: rel.co_occurrence_count for key, rel in mapper.relationships.items()}
    assert after == before


def test_without_a_key_each_request_still_counts() -> None:
    client = _client("alice")
    body = {"text": SECRET_TEXT}

    client.post("/v1/intelligence/entities:extract", json=body)
    client.post("/v1/intelligence/entities:extract", json=body)

    assert set(_mention_counts("alice")) == {2}


def test_reusing_a_key_for_a_different_request_is_rejected() -> None:
    client = _client("alice")
    headers = {"Idempotency-Key": "req-1"}
    client.post("/v1/intelligence/entities:extract", json={"text": SECRET_TEXT}, headers=headers)

    resp = client.post(
        "/v1/intelligence/entities:extract", json={"text": "Bob visited Paris"}, headers=headers
    )

    assert resp.status_code == 409


def test_idempotency_keys_are_per_user() -> None:
    headers = {"Idempotency-Key": "shared-key"}
    _client("alice").post(
        "/v1/intelligence/entities:extract", json={"text": SECRET_TEXT}, headers=headers
    )

    bob = _client("bob").post(
        "/v1/intelligence/entities:extract", json={"text": SECRET_TEXT}, headers=headers
    )

    assert bob.status_code == 200
    assert routes._tenant_stores["bob"].recognizer.entities
