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
    assert not routes._tenant_stores["bob"].mapper.relationships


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


def test_tenant_store_count_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(routes, "MAX_TENANT_STORES", 2)
    for user in ("u1", "u2"):
        _client(user).get("/v1/intelligence/relationships:network")
    # Using u1 again makes u2 the least recently used one.
    _client("u1").get("/v1/intelligence/relationships:network")
    _client("u3").get("/v1/intelligence/relationships:network")

    assert list(routes._tenant_stores) == ["u1", "u3"]


def test_dropping_a_store_is_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(routes, "MAX_TENANT_STORES", 1)
    _client("u1").get("/v1/intelligence/relationships:network")
    with caplog.at_level("WARNING", logger=routes.logger.name):
        _client("u2").get("/v1/intelligence/relationships:network")

    assert list(routes._tenant_stores) == ["u2"]
    assert "HIPPOCAMPAI_INTELLIGENCE_MAX_TENANT_STORES" in caplog.text


def test_stores_are_kept_for_every_user_by_default() -> None:
    assert routes.MAX_TENANT_STORES == 0
    for n in range(5):
        _client(f"u{n}").get("/v1/intelligence/relationships:network")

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
