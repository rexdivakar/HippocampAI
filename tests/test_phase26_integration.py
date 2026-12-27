"""Phase 26 integration tests: PostgreSQL parity and cross-process update concurrency."""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import os
import re
import uuid
from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client import QdrantClient

from hippocampai.consistency import (
    MutationStore,
    create_lifecycle_state_store,
    create_mutation_store,
)
from hippocampai.consistency.errors import StaleOperationError, VersionConflictError
from hippocampai.services.memory_service import MemoryManagementService
from hippocampai.storage.local_store import LocalMemoryKVStore
from hippocampai.vector.qdrant_store import QdrantStore

pytestmark = pytest.mark.integration


def _pg_config_dict() -> dict[str, object] | None:
    host = os.getenv("POSTGRES_TEST_HOST") or os.getenv("POSTGRES_HOST")
    if not host or host not in {"127.0.0.1", "localhost"}:
        return None
    return {
        "host": host,
        "port": int(os.getenv("POSTGRES_TEST_PORT") or os.getenv("POSTGRES_PORT") or 5432),
        "db": os.getenv("POSTGRES_TEST_DB") or os.getenv("POSTGRES_DB") or "hippocampai",
        "user": os.getenv("POSTGRES_TEST_USER") or os.getenv("POSTGRES_USER") or "hippocampai",
        "password": os.getenv("POSTGRES_TEST_PASSWORD") or os.getenv("POSTGRES_PASSWORD") or "",
    }


def _pg_config_obj(params: dict[str, object], sqlite_path: str = "unused.db") -> SimpleNamespace:
    return SimpleNamespace(
        db_type="postgres",
        postgres_host=params["host"],
        postgres_port=params["port"],
        postgres_db=params["db"],
        postgres_user=params["user"],
        postgres_password=params["password"],
        sqlite_path=sqlite_path,
    )


def _cleanup_pg(params: dict[str, object], user_prefix: str, memory_ids: list[str]) -> None:
    try:
        import psycopg2

        conn = psycopg2.connect(
            host=params["host"],
            port=int(params["port"]),
            dbname=params["db"],
            user=params["user"],
            password=params["password"],
            connect_timeout=5,
        )
        try:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM memory_mutations WHERE user_id LIKE %s", (user_prefix + "%",)
                )
                cur.execute(
                    "DELETE FROM memory_tombstones WHERE user_id LIKE %s", (user_prefix + "%",)
                )
                for memory_id in memory_ids:
                    cur.execute(
                        "DELETE FROM memory_entity_versions WHERE memory_id = %s", (memory_id,)
                    )
                cur.execute(
                    "DELETE FROM lifecycle_state WHERE namespace = 'memory_access' AND user_id LIKE %s",
                    (user_prefix + "%",),
                )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        pass


def _pg_reserve_worker(params: dict[str, object], barrier, queue, worker_name: str) -> None:
    store = create_mutation_store(_pg_config_obj(params))
    barrier.wait()
    memory_id = params["memory_id"]
    user_id = params["user_id"]
    try:
        record, _ = store.begin_operation(
            user_id=user_id,
            memory_id=memory_id,
            operation="update",
            payload={"text": worker_name},
            expected_version=1,
            claim_owner=worker_name,
            lease_seconds=30,
        )
        completed = store.complete_operation(
            record.operation_id,
            result={"id": memory_id, "user_id": user_id, "text": worker_name},
            mark_version={
                "memory_id": memory_id,
                "user_id": user_id,
                "create": False,
                "deleted": False,
            },
            fencing_token=record.fencing_token,
            owner=worker_name,
        )
        queue.put(
            (
                worker_name,
                "ok",
                completed.status if completed else None,
                store.get_current_version(memory_id),
            )
        )
    except Exception as exc:  # noqa: BLE001
        queue.put((worker_name, type(exc).__name__, str(exc), store.get_current_version(memory_id)))
    finally:
        store.close()


def _pg_counter_worker(params: dict[str, object], barrier, queue, worker_name: str) -> None:
    store = create_lifecycle_state_store(_pg_config_obj(params))
    barrier.wait()
    key = params["access_key"]
    user_id = params["user_id"]

    def increment(existing):
        count = int(existing.get("access_count", 0)) if existing else 0
        return {"memory_id": key, "user_id": user_id, "access_count": count + 1}

    try:
        for _ in range(5):
            store.update("memory_access", key, increment, user_id=user_id)
        queue.put((worker_name, "ok"))
    except Exception as exc:  # noqa: BLE001
        queue.put((worker_name, type(exc).__name__, str(exc)))
    finally:
        store.close()


class Dimension8Embedder:
    dimension = 8

    def encode(self, texts):
        out = []
        for text in texts:
            vec = np.zeros(self.dimension, dtype=np.float32)
            for word in re.findall(r"\w+", text.lower()):
                vec[int.from_bytes(word.encode()[:2], "little") % self.dimension] += 1.0
            norm = np.linalg.norm(vec)
            out.append(vec / norm if norm else vec)
        return np.array(out)

    def encode_single(self, text):
        return self.encode([text])[0]


class NoopReranker:
    def rerank(self, query, candidates, top_k=20):
        return [(doc_id, text, score, 0.0) for doc_id, text, score in candidates][:top_k]


def _build_service(
    *,
    qdrant_url: str,
    qdrant_api_key: str,
    collection_facts: str,
    collection_prefs: str,
    store,
) -> MemoryManagementService:
    qdrant = QdrantStore(
        url=qdrant_url,
        api_key=qdrant_api_key,
        collection_facts=collection_facts,
        collection_prefs=collection_prefs,
        dimension=8,
    )
    return MemoryManagementService(
        qdrant_store=qdrant,
        embedder=Dimension8Embedder(),
        reranker=NoopReranker(),
        redis_store=LocalMemoryKVStore(cache_ttl=30),
        mutation_store=store,
        enable_conflict_resolution=False,
        enable_truth_maintenance=False,
    )


def _service_update_worker(params: dict[str, object], barrier, queue, worker_name: str) -> None:
    try:
        if params.get("backend") == "postgres":
            store = create_mutation_store(_pg_config_obj(params["pg"]))
        else:
            store = MutationStore(str(params["sqlite_path"]))
        service = _build_service(
            qdrant_url=str(params["qdrant_url"]),
            qdrant_api_key=str(params["qdrant_api_key"]),
            collection_facts=str(params["collection_facts"]),
            collection_prefs=str(params["collection_prefs"]),
            store=store,
        )
        barrier.wait()
        try:
            memory = asyncio.run(
                service.update_memory(
                    memory_id=str(params["memory_id"]),
                    text=f"text from {worker_name}",
                    expected_version=int(params["expected_version"]),
                )
            )
            if memory is None:
                queue.put((worker_name, "none", None))
            else:
                queue.put((worker_name, "ok", memory.text))
        except Exception as exc:  # noqa: BLE001
            queue.put((worker_name, type(exc).__name__, str(exc)))
        finally:
            close = getattr(store, "close", None)
            if close is not None:
                close()
    except Exception as exc:  # noqa: BLE001
        queue.put((worker_name, type(exc).__name__, f"setup: {exc}"))


@pytest.fixture
def pg_params():
    params = _pg_config_dict()
    if params is None:
        pytest.skip("disposable PostgreSQL env is not configured")
    pytest.importorskip("psycopg2")
    pytest.importorskip("asyncpg")
    from hippocampai.deployment.metadata import migrate_metadata

    config = _pg_config_obj(params)
    migrate_metadata(config)
    yield params


class TestPostgresMutationParity:
    def test_pg_leases_fencing_idempotent_complete_and_stale_rejection(self, pg_params):
        store = create_mutation_store(_pg_config_obj(pg_params))
        token = uuid.uuid4().hex[:10]
        user = f"phase26-pg-{token}"
        memory_id = f"pg-memory-{token}"
        try:
            assert store.set_created_version(memory_id, user) == 1
            with pytest.raises(VersionConflictError):
                store.begin_operation(
                    user_id=user,
                    memory_id=memory_id,
                    operation="update",
                    payload={"text": "bad"},
                    expected_version=0,
                )
            record, created = store.begin_operation(
                user_id=user,
                memory_id=memory_id,
                operation="update",
                payload={"text": "first"},
                expected_version=1,
                claim_owner="pg-a",
                lease_seconds=0.05,
            )
            assert created is True and record.reserved_version == 2 and record.fencing_token == 1
            import time

            time.sleep(0.07)
            claimed = store.claim_operation(record.operation_id, owner="pg-b", lease_seconds=5)
            assert claimed is not None and claimed.fencing_token == 2
            with pytest.raises(StaleOperationError):
                store.complete_operation(
                    record.operation_id,
                    result={"id": memory_id, "user_id": user, "text": "stale"},
                    mark_version={
                        "memory_id": memory_id,
                        "user_id": user,
                        "create": False,
                        "deleted": False,
                    },
                    fencing_token=1,
                    owner="pg-a",
                )
            assert store.get_current_version(memory_id) == 1
            first = store.complete_operation(
                record.operation_id,
                result={"id": memory_id, "user_id": user, "text": "fresh"},
                mark_version={
                    "memory_id": memory_id,
                    "user_id": user,
                    "create": False,
                    "deleted": False,
                },
                fencing_token=2,
                owner="pg-b",
            )
            assert first is not None and first.status == "completed"
            assert store.get_current_version(memory_id) == 2
            assert store.get_committed_result(memory_id)["text"] == "fresh"
            second = store.complete_operation(
                record.operation_id,
                result={"id": memory_id, "user_id": user, "text": "fresh"},
                mark_version={
                    "memory_id": memory_id,
                    "user_id": user,
                    "create": False,
                    "deleted": False,
                },
                fencing_token=2,
                owner="pg-b",
            )
            assert second is not None
            assert store.get_current_version(memory_id) == 2
        finally:
            store.close()
            _cleanup_pg(pg_params, user, [memory_id])

    def test_pg_multiprocess_same_expected_version_only_one_wins(self, pg_params):
        store = create_mutation_store(_pg_config_obj(pg_params))
        token = uuid.uuid4().hex[:10]
        user = f"phase26-pgrace-{token}"
        memory_id = f"pg-race-{token}"
        store.set_created_version(memory_id, user)
        store.close()
        ctx = mp.get_context("spawn")
        barrier = ctx.Barrier(2)
        queue = ctx.Queue()
        params = {
            **pg_params,
            "memory_id": memory_id,
            "user_id": user,
        }
        workers = [
            ctx.Process(target=_pg_reserve_worker, args=(params, barrier, queue, "pg-a")),
            ctx.Process(target=_pg_reserve_worker, args=(params, barrier, queue, "pg-b")),
        ]
        for proc in workers:
            proc.start()
        results = [queue.get(timeout=30) for _ in workers]
        for proc in workers:
            proc.join(timeout=30)
            assert proc.exitcode == 0
        assert len([r for r in results if r[1] == "ok"]) == 1, results
        assert len([r for r in results if r[1] == "VersionConflictError"]) == 1, results
        reopened = create_mutation_store(_pg_config_obj(pg_params))
        try:
            assert reopened.get_current_version(memory_id) == 2
            winner = next(r[0] for r in results if r[1] == "ok")
            assert reopened.get_committed_result(memory_id)["text"] == winner
        finally:
            reopened.close()
            _cleanup_pg(pg_params, user, [memory_id])

    def test_pg_atomic_lifecycle_update_across_processes(self, pg_params):
        store = create_lifecycle_state_store(_pg_config_obj(pg_params))
        token = uuid.uuid4().hex[:10]
        user = f"phase26-pgaccess-{token}"
        key = f"access-{token}"
        ctx = mp.get_context("spawn")
        barrier = ctx.Barrier(2)
        queue = ctx.Queue()
        params = {**pg_params, "access_key": key, "user_id": user}
        workers = [
            ctx.Process(target=_pg_counter_worker, args=(params, barrier, queue, "pg-a")),
            ctx.Process(target=_pg_counter_worker, args=(params, barrier, queue, "pg-b")),
        ]
        for proc in workers:
            proc.start()
        results = [queue.get(timeout=30) for _ in workers]
        for proc in workers:
            proc.join(timeout=30)
            assert proc.exitcode == 0
        assert all(r[1] == "ok" for r in results), results
        stored = store.get("memory_access", key)
        assert stored is not None and stored["access_count"] == 10
        store.close()
        _cleanup_pg(pg_params, user, [])


@pytest.fixture
def qdrant_env():
    url = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
    key = os.getenv("QDRANT_API_KEY", "")
    client = QdrantClient(url=url, api_key=key or None, timeout=5)
    try:
        client.get_collections()
    except Exception:
        pytest.skip("Qdrant server is not available")
    return url, key


class TestCrossProcessServiceUpdates:
    @pytest.mark.parametrize("backend", ["sqlite", "postgres"])
    def test_concurrent_service_updates_same_expected_version_across_processes(
        self, backend, qdrant_env, tmp_path
    ):
        pg_params = _pg_config_dict()
        if backend == "postgres":
            if pg_params is None:
                pytest.skip("PostgreSQL not configured")
            pytest.importorskip("psycopg2")
            pytest.importorskip("asyncpg")
            from hippocampai.deployment.metadata import migrate_metadata

            migrate_metadata(_pg_config_obj(pg_params))
        url, key = qdrant_env
        token = uuid.uuid4().hex[:10]
        facts = f"phase26_it_facts_{token}"
        prefs = f"phase26_it_prefs_{token}"
        locks = f"{facts}_locks"
        sqlite_path = str(tmp_path / "service_mutations.db")

        if backend == "postgres":
            store = create_mutation_store(_pg_config_obj(pg_params))
        else:
            store = MutationStore(sqlite_path)
        service = _build_service(
            qdrant_url=url,
            qdrant_api_key=key,
            collection_facts=facts,
            collection_prefs=prefs,
            store=store,
        )
        memory = asyncio.run(
            service.create_memory(
                text="initial text",
                user_id="race-user",
                memory_type="fact",
                check_conflicts=False,
            )
        )
        assert store.get_current_version(memory.id) == 1
        # Fresh service instances in children share the same durable metadata store
        # and Qdrant collections; invalidate any parent cache state.
        close = getattr(store, "close", None)
        if close:
            close()

        ctx = mp.get_context("spawn")
        barrier = ctx.Barrier(2)
        queue = ctx.Queue()
        params: dict[str, object] = {
            "backend": backend,
            "sqlite_path": sqlite_path,
            "pg": pg_params,
            "qdrant_url": url,
            "qdrant_api_key": key,
            "collection_facts": facts,
            "collection_prefs": prefs,
            "memory_id": memory.id,
            "expected_version": 1,
        }
        workers = [
            ctx.Process(target=_service_update_worker, args=(params, barrier, queue, "proc-a")),
            ctx.Process(target=_service_update_worker, args=(params, barrier, queue, "proc-b")),
        ]
        for proc in workers:
            proc.start()
        results = [queue.get(timeout=45) for _ in workers]
        for proc in workers:
            proc.join(timeout=45)
            assert proc.exitcode == 0
        successes = [r for r in results if r[1] == "ok"]
        conflicts = [r for r in results if r[1] == "VersionConflictError"]
        assert len(successes) == 1, results
        assert len(conflicts) == 1, results
        winner_name = successes[0][0]
        expected_text = f"text from {winner_name}"

        # Read final state with a fresh service instance.
        verify_store = (
            create_mutation_store(_pg_config_obj(pg_params))
            if backend == "postgres"
            else MutationStore(sqlite_path)
        )
        verifier = _build_service(
            qdrant_url=url,
            qdrant_api_key=key,
            collection_facts=facts,
            collection_prefs=prefs,
            store=verify_store,
        )
        current = asyncio.run(verifier.get_memory(memory.id, track_access=False))
        assert current is not None and current.text == expected_text
        assert verify_store.get_current_version(memory.id) == 2
        committed = verify_store.get_committed_result(memory.id)
        assert committed is not None and committed["text"] == expected_text

        # Cleanup disposable Qdrant collections and metadata rows.
        close = getattr(verify_store, "close", None)
        if close:
            close()
        if backend == "postgres":
            _cleanup_pg(pg_params, "race-user", [memory.id])
        client = QdrantClient(url=url, api_key=key or None, timeout=5)
        for name in (facts, prefs, locks):
            try:
                if client.collection_exists(name):
                    client.delete_collection(name)
            except Exception:
                pass
