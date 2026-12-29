"""Phase 95: content/durable cache correctness and hard token budgets."""

from __future__ import annotations

import asyncio
import threading
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from hippocampai.context.assembler import ContextAssembler, count_context_tokens
from hippocampai.context.models import ContextConstraints, ContextPack, SelectedItem
from hippocampai.models.memory import Memory, MemoryType, RetrievalResult
from tests.test_phase82_backup_disaster_recovery import _make_backup, _mutate_live_state
from tests.test_phase91_reliability_coverage import _client

pytestmark = pytest.mark.unit


def test_sync_query_cache_invalidates_stale_text_after_out_of_band_payload_edit(
    monkeypatch, tmp_path
):
    client = _client(monkeypatch, tmp_path)
    memory = client.remember("Alice prefers green tea", user_id="alice")
    first = client.recall("green tea", user_id="alice")
    assert first and first[0].memory.text == "Alice prefers green tea"
    assert client._query_result_cache

    collection = memory.collection_name(
        client.config.collection_facts, client.config.collection_prefs
    )
    point = client.qdrant.get(collection, memory.id)
    assert point is not None
    payload = dict(point["payload"])
    original_updated_at = payload.get("updated_at")
    payload["text"] = "Alice prefers black coffee"
    # Out-of-band payload edit deliberately keeps the same updated_at timestamp.
    payload["updated_at"] = original_updated_at
    client.qdrant.update(collection_name=collection, id=memory.id, payload=payload)
    # Verify live payload really changed without durable version bump.
    live = client.qdrant.get(collection, memory.id)
    assert live is not None and live["payload"]["text"] == "Alice prefers black coffee"
    # Old cached result must fail closed against the live content version.
    keys = list(client._query_result_cache.keys())
    assert keys
    assert client._sync_query_cache_get(keys[0], user_id="alice") is None

    refreshed = client.recall("green tea", user_id="alice")
    assert refreshed
    assert refreshed[0].memory.text != "Alice prefers green tea"
    assert refreshed[0].memory.text == "Alice prefers black coffee"


def test_sync_query_cache_key_includes_durable_cache_generation(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    control = client.mutation_coordinator.control_store
    gen0 = control.get_cache_generation("query")
    key_gen0 = client._sync_query_cache_key("tea", "alice", None, 5, None, 1.0, gen0)
    gen1 = control.bump_cache_generation("query")
    assert gen1 == gen0 + 1
    assert control.get_cache_generation("query") == gen1
    key_gen1 = client._sync_query_cache_key("tea", "alice", None, 5, None, 1.0, gen1)
    assert key_gen0 and key_gen1 and key_gen0 != key_gen1

    memory = client.remember("Dana likes oolong tea", user_id="dana")
    first = client.recall("oolong tea", user_id="dana")
    assert first and first[0].memory.id == memory.id
    # A restore/rollback on another worker bumps the durable generation; old
    # cache entries are unreachable and the next recall recomputes.
    control.bump_cache_generation("query")
    second = client.recall("oolong tea", user_id="dana")
    assert second and second[0].memory.id == memory.id


def test_restore_and_rollback_bump_durable_cache_generation(tmp_path):
    f = _make_backup(tmp_path, with_derived=False, name="p95-restore")
    config, auth, jobs, lexical, span, graph, extra, qdrant, backup_dir, _manifest = f
    _mutate_live_state(config, auth, jobs, lexical, span, graph, extra, qdrant)
    before = 0
    result = __import__(
        "hippocampai.deployment.store_backup", fromlist=["restore_all_stores"]
    ).restore_all_stores(
        backup_dir,
        config,
        qdrant_store=qdrant,
        force=True,
        extra_sqlite=extra,
        graph_path=graph,
    )
    generation = result["cache_invalidation"]["cache_generation"]
    assert generation > before
    assert result["cache_invalidation"]["durable_cache_generation_bumped"] is True
    assert result["cache_invalidated"] is True
    from hippocampai.consistency.control_store import ControlStore

    control = ControlStore.for_config(config)
    assert control.get_cache_generation("query") == generation
    rollback_result = __import__(
        "hippocampai.deployment.store_backup", fromlist=["rollback_restore_staging"]
    ).rollback_restore_staging(
        result["staging_dir"], qdrant_store=qdrant, config=config, force=True
    )
    assert rollback_result["cache_generation"] > generation
    assert control.get_cache_generation("query") == rollback_result["cache_generation"]


def test_durable_cache_generation_is_visible_to_other_worker_processes(tmp_path):
    import os
    import subprocess
    import sys

    from hippocampai.consistency.control_store import ControlStore

    root = __import__("pathlib").Path(__file__).resolve().parents[1]
    config_path = tmp_path / "auth.db.control.db"
    control = ControlStore(sqlite_path=config_path, db_type="sqlite")
    generation = control.bump_cache_generation("query")
    child_script = tmp_path / "read_generation.py"
    child_script.write_text(
        "import sys\n"
        "from hippocampai.consistency.control_store import ControlStore\n"
        "control = ControlStore(sqlite_path=sys.argv[1], db_type='sqlite')\n"
        "print(control.get_cache_generation('query'))\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")
    proc = subprocess.run(
        [sys.executable, str(child_script), str(config_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert int(proc.stdout.strip()) == generation
    assert control.bump_cache_generation("query") == generation + 1


class _FakeRedisStore:
    def __init__(self, initial: dict | None = None):
        self.data = dict(initial or {})

    async def get(self, key):
        return self.data.get(key)

    async def set(self, key, value, ttl_seconds=None):
        self.data[key] = value
        return True

    async def delete(self, key):
        return self.data.pop(key, None) is not None

    async def sadd(self, key, *values):
        self.data.setdefault(key, set()).update(values)
        return len(values)

    async def smembers(self, key):
        return set(self.data.get(key) or set())


class _FakeRedis:
    def __init__(self, initial_memory: dict | None = None, initial_cache: dict | None = None):
        self.memory = dict(initial_memory or {})
        self.store = _FakeRedisStore(initial_cache)
        self.ttl = 60

    async def get_memory(self, memory_id):
        return self.memory.get(memory_id)

    async def set_memory(self, memory_id, payload):
        self.memory[memory_id] = payload

    async def delete_memory(self, memory_id):
        self.memory.pop(memory_id, None)


def test_service_get_memory_rejects_stale_cached_payload_after_out_of_band_edit():
    from hippocampai.services.memory_service import MemoryManagementService

    now = Memory.model_fields["created_at"].default_factory()
    cached = Memory(
        id="m-stale",
        text="old cached text",
        user_id="alice",
        type=MemoryType.FACT,
        importance=5.0,
        confidence=0.9,
        tags=[],
        created_at=now,
        updated_at=now,
    ).model_dump(mode="json")
    live_payload = dict(cached)
    live_payload["text"] = "fresh live text"
    live_payload["is_deleted"] = False
    live_payload["is_archived"] = False

    qdrant = SimpleNamespace(
        collection_facts="facts",
        collection_prefs="prefs",
        get=lambda collection_name, id: (
            {"id": id, "payload": dict(live_payload)} if collection_name == "facts" else None
        ),
        get_many=lambda collection, ids: [
            {"id": mid, "payload": dict(live_payload)} for mid in ids if mid == "m-stale"
        ],
    )
    service = MemoryManagementService.__new__(MemoryManagementService)
    service.qdrant = qdrant
    service.redis = _FakeRedis(initial_memory={"m-stale": cached})
    service.mutation_coordinator = None
    service.enable_lifecycle_management = False
    service._cache_outage_warned = False
    fetched = asyncio.run(service.get_memory("m-stale", track_access=False))
    assert fetched is not None
    assert fetched.text == "fresh live text"
    assert service.redis.memory["m-stale"]["text"] == "fresh live text"


def test_service_recall_rejects_stale_query_cache_after_out_of_band_edit():
    from hippocampai.services.memory_service import MemoryManagementService

    now = Memory.model_fields["created_at"].default_factory()
    cached_memory = Memory(
        id="m1",
        text="stale cached tea",
        user_id="alice",
        type=MemoryType.FACT,
        importance=5.0,
        confidence=0.9,
        tags=[],
        created_at=now,
        updated_at=now,
    )
    live_payload = cached_memory.model_dump(mode="json")
    live_payload["text"] = "fresh live tea"
    live_payload["is_deleted"] = False
    live_payload["is_archived"] = False
    cached_result = RetrievalResult(memory=cached_memory, score=0.9)
    qdrant = SimpleNamespace(
        collection_facts="facts",
        collection_prefs="prefs",
        get_many=lambda collection, ids: [
            {"id": mid, "payload": dict(live_payload)} for mid in ids if mid == "m1"
        ],
    )
    service = MemoryManagementService.__new__(MemoryManagementService)
    service.qdrant = qdrant
    service.mutation_coordinator = None
    service.truth_maintenance = None
    service.enable_lifecycle_management = False
    service.enable_reranking = True
    service.enable_graph_retrieval = False
    service.query_cache_ttl = 60
    service._cache_outage_warned = False
    key = service._generate_query_cache_key(
        "tea", "alice", None, 5, None, None, "0", 0
    )
    service.redis = _FakeRedis(
        initial_cache={
            key: [cached_result.model_dump(mode="json")],
            "hippocampai:bm25_write_version:alice": 0,
        }
    )
    calls = {"retrieve": 0}
    fresh_result = RetrievalResult(
        memory=Memory(
            id="m1",
            text="fresh live tea",
            user_id="alice",
            type=MemoryType.FACT,
            importance=5.0,
            confidence=0.9,
            tags=[],
            created_at=now,
            updated_at=now,
        ),
        score=0.9,
    )

    class Retriever:
        profile = "balanced"
        graph_retriever = None

        def needs_bm25_rebuild(self, user_id, version):
            return False

        def retrieve(self, **kwargs):
            calls["retrieve"] += 1
            return [fresh_result]

    service.retriever = Retriever()
    results = asyncio.run(service.recall_memories("tea", "alice", k=5))
    assert calls["retrieve"] == 1
    assert results and results[0].memory.text == "fresh live tea"


def test_concurrent_query_cache_fills_and_mutations_remain_consistent(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    memory = client.remember("Concurrent memory initial text", user_id="alice")
    errors: list[BaseException] = []
    seen: list[str] = []
    lock = threading.Lock()

    def reader():
        try:
            for _ in range(6):
                rows = client.recall("concurrent memory", user_id="alice")
                if rows:
                    with lock:
                        seen.append(rows[0].memory.text)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def writer():
        try:
            updated = client.update_memory(
                memory.id, text="Concurrent memory updated text"
            )
            if updated is None:
                raise RuntimeError("concurrent update returned None")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=reader) for _ in range(4)]
    threads.append(threading.Thread(target=writer))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not errors
    assert all(text in {"Concurrent memory initial text", "Concurrent memory updated text"} for text in seen)
    final = client.recall("concurrent memory", user_id="alice")
    assert final and final[0].memory.text == "Concurrent memory updated text"


def test_context_assembler_enforces_actual_formatted_budget_with_tokenizer():
    class CharTokenizer:
        def encode(self, text, add_special_tokens=False):
            return list(range(len(text)))

    class TokenClient:
        tokenizer = CharTokenizer()

        def __init__(self):
            now = datetime.now(timezone.utc)
            self.results = [
                RetrievalResult(
                    memory=Memory(
                        id="m1",
                        text="alpha " * 40,
                        user_id="alice",
                        type=MemoryType.FACT,
                        created_at=now,
                        updated_at=now,
                    ),
                    score=0.9,
                ),
                RetrievalResult(
                    memory=Memory(
                        id="m2",
                        text="beta " * 40,
                        user_id="alice",
                        type=MemoryType.FACT,
                        created_at=now,
                        updated_at=now,
                    ),
                    score=0.8,
                ),
            ]

        def recall(self, **kwargs):
            return self.results

    constraints = ContextConstraints(
        token_budget=100,
        max_items=3,
        recency_bias=0.0,
        min_relevance=0.0,
        deduplicate=False,
        include_timestamps=True,
        include_provenance=True,
    )
    pack = ContextAssembler(TokenClient()).assemble_context(
        query="alpha", user_id="alice", constraints=constraints
    )
    assert pack.metadata["token_counter_method"] == "client_tokenizer"
    assert pack.metadata["budget_enforced"] is True
    assert pack.total_tokens == len(pack.final_context_text)
    assert pack.total_tokens <= 100
    assert pack.metadata["prompt_text_tokens"] == pack.total_tokens
    assert count_context_tokens(pack.final_context_text, client=TokenClient()) == (
        pack.total_tokens
    )


def test_context_assembler_hard_budget_trim_is_fail_closed_no_tokenizer():
    class HugeClient:
        def recall(self, **kwargs):
            now = datetime.now(timezone.utc)
            return [
                RetrievalResult(
                    memory=Memory(
                        id="m1",
                        text="x" * 2000,
                        user_id="alice",
                        type=MemoryType.FACT,
                        metadata={"has_conflict": True},
                        created_at=now,
                        updated_at=now,
                    ),
                    score=0.9,
                )
            ]

    pack = ContextAssembler(HugeClient()).assemble_context(
        query="x",
        user_id="alice",
        constraints=ContextConstraints(
            token_budget=100,
            max_items=1,
            recency_bias=0.0,
            min_relevance=0.0,
            include_timestamps=True,
            include_provenance=True,
        ),
    )
    assert pack.metadata["budget_enforced"] is True
    assert pack.total_tokens == len(pack.final_context_text) // 4 + 1
    assert pack.total_tokens <= 100
    assert pack.metadata["tokens_remaining"] == 100 - pack.total_tokens


def test_rest_context_routes_reject_oversized_pack_and_report_actual_tokens():
    from hippocampai.api import context_routes

    class FakeClient:
        def __init__(self, pack):
            self.pack = pack

        def assemble_context(self, **kwargs):
            return self.pack

    now = datetime.now(timezone.utc)
    selected = [
        SelectedItem(
            memory_id="m1",
            text="short",
            memory_type="fact",
            relevance_score=0.9,
            importance=5.0,
            created_at=now,
            token_count=2,
        )
    ]
    oversized = ContextPack(
        final_context_text="x" * 1000,
        citations=["m1"],
        selected_items=selected,
        total_tokens=1,
        query="q",
        user_id="alice",
    )
    request = context_routes.AssembleContextRequest(
        query="q", user_id="alice", token_budget=100
    )
    http_request = SimpleNamespace(
        state=SimpleNamespace(),
        app=SimpleNamespace(state=SimpleNamespace(user_auth_enabled=False)),
    )
    with pytest.raises(HTTPException) as exc:
        context_routes.assemble_context(
            request, http_request, client=FakeClient(oversized)
        )
    assert exc.value.status_code == 400
    assert "hard token budget" in exc.value.detail

    valid_pack = ContextPack(
        final_context_text="1. short",
        citations=["m1"],
        selected_items=selected,
        total_tokens=3,
        query="q",
        user_id="alice",
    )
    ok = context_routes.assemble_context(
        request, http_request, client=FakeClient(valid_pack)
    )
    assert ok.total_tokens == 3
    text_result = context_routes.assemble_context_text(
        request, http_request, client=FakeClient(valid_pack)
    )
    assert text_result["token_count"] == count_context_tokens("1. short")
    assert text_result["token_count"] <= 100


def test_mcp_assemble_context_tool_enforces_hard_budget():
    pytest.importorskip("mcp.server.mcpserver")
    from mcp.client import Client

    from hippocampai.mcp_server import build_server

    now = datetime.now(timezone.utc)
    selected = [
        SelectedItem(
            memory_id="m1",
            text="short",
            memory_type="fact",
            relevance_score=0.9,
            importance=5.0,
            created_at=now,
            token_count=2,
        )
    ]

    class FakeClient:
        config = SimpleNamespace(query_max_chars=4096, query_max_tokens=512)

        def __init__(self, text):
            self.text = text

        def assemble_context(self, query, user_id, token_budget, max_items):
            return ContextPack(
                final_context_text=self.text,
                citations=["m1"],
                selected_items=selected,
                total_tokens=len(self.text) // 4 + 1,
                query=query,
                user_id=user_id,
            )

    async def invoke(text, budget=100):
        fake = FakeClient(text)
        async with Client(build_server("alice", client_factory=lambda: fake)) as client:
            return await client.call_tool(
                "assemble_context", {"query": "q", "token_budget": budget}
            )

    valid = asyncio.run(invoke("1. short", budget=100))
    assert not valid.is_error
    assert valid.structured_content["token_count"] <= 100
    assert valid.structured_content["context"] == "1. short"

    rejected = asyncio.run(invoke("x" * 1000, budget=100))
    assert rejected.is_error
    assert "hard token budget" in rejected.content[0].text
