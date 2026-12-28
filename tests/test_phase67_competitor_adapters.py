"""Phase 67 competitor adapter registry, readiness and blocked-path tests.

These tests are fully offline: no competitor package, service, credential or
network is required. Optional SDK imports are mocked only to verify the real
Mem0/Zep/LangGraph wrappers still map results correctly; blocked engines must
always raise ``EngineUnavailableError`` and never return fake memories/scores.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from bench.eval.engines import (
    ENGINE_PINS,
    ENGINE_SPECS,
    ENGINES,
    PACKAGE_PINS,
    WORKLOAD_PROTOCOL,
    EngineUnavailableError,
    build_engine,
    comparison_protocol,
    engine_availability,
)
from bench.eval.engines import registry as registry_module
from bench.eval.engines.baselines import BM25SparseAdapter
from bench.eval.engines.cognee import CogneeAdapter
from bench.eval.engines.graphiti import GraphitiAdapter
from bench.eval.engines.hippocampai import build as build_hippocampai
from bench.eval.engines.hippocampai import build_optimized as build_hippocampai_optimized
from bench.eval.engines.langgraph import build as build_langgraph
from bench.eval.engines.letta import LettaAdapter
from bench.eval.engines.mem0 import Mem0Adapter
from bench.eval.engines.memos import MemOS, MemOSAdapter
from bench.eval.engines.supermemory import SuperMemoryAdapter, SupermemoryAdapter
from bench.eval.engines.zep import ZepAdapter

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_ENGINES = {
    "hippocampai",
    "hippocampai_optimized",
    "mem0",
    "zep",
    "graphiti",
    "langgraph",
    "letta",
    "memos",
    "cognee",
    "supermemory",
    "raw_history",
    "bm25_sparse",
    "dense_qdrant",
    "dense_sparse_hybrid",
}
REQUIRED_TRACK_A = {
    "raw_history",
    "bm25_sparse",
    "dense_qdrant",
    "dense_sparse_hybrid",
}
REQUIRED_TRACK_B = {
    "hippocampai",
    "hippocampai_optimized",
    "mem0",
    "zep",
    "graphiti",
    "langgraph",
    "letta",
    "memos",
    "cognee",
    "supermemory",
}
BLOCKED_UNVERIFIED = {
    "graphiti": GraphitiAdapter,
    "letta": LettaAdapter,
    "memos": MemOSAdapter,
    "cognee": CogneeAdapter,
    "supermemory": SupermemoryAdapter,
}


def _clear_credential_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "OPENAI_API_KEY",
        "MEM0_CONFIG_JSON",
        "ZEP_API_KEY",
        "ZEP_INDEX_DELAY_S",
        "LETTA_API_KEY",
        "LETTA_BASE_URL",
        "NEO4J_URI",
        "NEO4J_USER",
        "NEO4J_PASSWORD",
        "BENCH_MODEL_PATH",
        "SUPERMEMORY_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_registry_covers_required_engines_tracks_and_protocol():
    assert set(ENGINE_SPECS) == set(ENGINES)
    assert REQUIRED_ENGINES <= set(ENGINE_SPECS)
    assert set(ENGINE_PINS) == set(ENGINE_SPECS)

    required_fields = {
        "label",
        "package",
        "import_name",
        "pin",
        "pin_status",
        "adapter_status",
        "deployment",
        "infrastructure",
        "required_env",
        "install_command",
        "fairness_track",
        "native_engine",
        "controlled_records",
        "expected_index_delay_s",
        "notes",
    }
    for name, spec in ENGINE_SPECS.items():
        assert required_fields <= set(spec), name
        assert spec["label"], name
        assert isinstance(spec["required_env"], list), name
        assert isinstance(spec["native_engine"], bool), name
        assert isinstance(spec["controlled_records"], bool), name
        assert spec["fairness_track"] in {
            "A_controlled_retrieval",
            "B_native_memory_engine",
        }
        assert not (spec["native_engine"] and spec["controlled_records"]), name
        assert spec["pin_status"] in {"verified", "unverified", "local", "builtin"}
        assert spec["adapter_status"] in {"implemented", "blocked_unverified"}
        assert "expected_index_delay_s" in spec

    track_a = {
        name
        for name, spec in ENGINE_SPECS.items()
        if spec["fairness_track"] == "A_controlled_retrieval"
    }
    track_b = {
        name
        for name, spec in ENGINE_SPECS.items()
        if spec["fairness_track"] == "B_native_memory_engine"
    }
    assert REQUIRED_TRACK_A <= track_a
    assert REQUIRED_TRACK_B <= track_b
    assert all(
        ENGINE_SPECS[name]["controlled_records"] and not ENGINE_SPECS[name]["native_engine"]
        for name in track_a
    )
    assert all(
        ENGINE_SPECS[name]["native_engine"] and not ENGINE_SPECS[name]["controlled_records"]
        for name in track_b
    )

    protocol = comparison_protocol()
    assert protocol["claims"]["real_competitor_scores_claimed_locally"] is False
    assert protocol["claims"]["blocked_engines_never_substituted"] is True
    assert protocol["engine_pins"] == ENGINE_PINS
    tracks = protocol["tracks"]
    assert set(tracks["A_controlled_retrieval"]["engines"]) == track_a
    assert set(tracks["B_native_memory_engine"]["engines"]) == track_b
    assert set(tracks["B_native_memory_engine"]["configurations"]) == track_b
    workload = protocol["workload"]
    assert workload["common"]["top_k"] == 5
    assert workload["embedding"]["model"] == "BAAI/bge-small-en-v1.5"
    assert set(workload["index_delays"]) == set(ENGINE_SPECS)
    assert workload["isolation"]["namespace"]
    assert workload["isolation"]["cleanup"]
    assert "BLOCKED" in workload["blocked_status_policy"]
    assert WORKLOAD_PROTOCOL["local_claims"]["real_competitor_scores_claimed_locally"] is False


def test_availability_reports_blocked_locally_without_claiming_installed(monkeypatch):
    _clear_credential_env(monkeypatch)
    monkeypatch.setattr(
        registry_module,
        "_module_available",
        lambda import_name: import_name is None,
    )

    availability = engine_availability()
    assert set(availability) == set(ENGINE_SPECS)
    for name in REQUIRED_TRACK_B - {"hippocampai", "hippocampai_optimized"}:
        info = availability[name]
        assert info["available"] is False, name
        assert info["status"] == "BLOCKED", name
        assert info["package_installed"] is False, name
        assert info["blocked_reason"], name
        assert "package_not_installed" in info["blocked_reason"], name
        assert info["install_command"], name
        assert info["required_env"] is not None

    # Local built-in controlled baseline remains available with zero imports.
    for name in ("bm25_sparse", "dense_sparse_hybrid", "raw_history", "no_memory"):
        info = availability[name]
        assert info["available"] is True, name
        assert info["status"] == "AVAILABLE", name
        assert info["blocked_reason"] is None, name
        assert info["package_installed"] is True, name
        assert info["verified"] is True, name

    # Unverified pins/adapters are never claimed available even if a module is found.
    for name in ("letta", "memos", "cognee", "supermemory"):
        info = availability[name]
        assert info["pin"] is None, name
        assert info["pin_status"] == "unverified", name
        assert info["pin_verified"] is False, name
        assert info["verified"] is False, name
        assert info["adapter_status"] == "blocked_unverified", name
        assert info["available"] is False, name
        assert "pin_unverified" in info["blocked_reason"], name
        assert "adapter_unverified" in info["blocked_reason"], name

    # Graphiti has a verified workflow pin but an unverified adapter/API.
    graphiti = availability["graphiti"]
    assert graphiti["pin"] == "graphiti-core==1.0.1"
    assert graphiti["pin_status"] == "verified"
    assert graphiti["pin_verified"] is True
    assert graphiti["adapter_status"] == "blocked_unverified"
    assert graphiti["adapter_verified"] is False
    assert graphiti["verified"] is False
    assert graphiti["available"] is False
    assert "adapter_unverified" in graphiti["blocked_reason"]

    # Workflow-pinned existing adapters have verified metadata but need package/env.
    for name in ("mem0", "zep", "langgraph"):
        info = availability[name]
        assert info["pin_status"] == "verified"
        assert info["pin_verified"] is True
        assert info["verified"] is True
        assert info["adapter_verified"] is True
        assert info["available"] is False
        assert info["package_installed"] is False
    assert availability["zep"]["requires_credentials"] is True
    assert availability["mem0"]["requires_credentials"] is True
    assert availability["langgraph"]["requires_credentials"] is False
    assert availability["zep"]["expected_index_delay_s"] == 1.0
    assert availability["zep"]["index_delay_env"] == "ZEP_INDEX_DELAY_S"


def test_availability_requires_credentials_and_never_unblocks_unverified(monkeypatch):
    _clear_credential_env(monkeypatch)
    monkeypatch.setattr(registry_module, "_module_available", lambda import_name: True)
    monkeypatch.setattr(registry_module, "_distribution_version", lambda package: None)

    availability = engine_availability()
    assert availability["mem0"]["available"] is False
    assert "missing_env" in availability["mem0"]["blocked_reason"]
    assert "OPENAI_API_KEY" in availability["mem0"]["blocked_reason"]
    assert availability["zep"]["available"] is False
    assert "ZEP_API_KEY" in availability["zep"]["blocked_reason"]

    # Credentials present -> implemented workflow-pinned adapters become available
    # (package probe mocked true); blocked-unverified engines stay blocked.
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("ZEP_API_KEY", "test-key")
    availability = engine_availability()
    assert availability["mem0"]["available"] is True
    assert availability["mem0"]["status"] == "AVAILABLE"
    assert availability["mem0"]["blocked_reason"] is None
    assert availability["zep"]["available"] is True
    assert availability["zep"]["status"] == "AVAILABLE"
    assert availability["langgraph"]["available"] is True

    for name in ("graphiti", "letta", "memos", "cognee", "supermemory"):
        info = availability[name]
        assert info["available"] is False, name
        assert info["status"] == "BLOCKED", name
        assert info["blocked_reason"], name

    # MEM0_CONFIG_JSON is accepted as an alternative provider configuration.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("MEM0_CONFIG_JSON", '{"vector_store": {}}')
    assert engine_availability()["mem0"]["available"] is True


def test_mem0_wrapper_remains_buildable_and_reports_explicit_errors(monkeypatch):
    _clear_credential_env(monkeypatch)
    monkeypatch.setattr(registry_module, "_distribution_version", lambda package: None)

    class _FakeMemory:
        def __init__(self) -> None:
            self.added: list[Any] = []
            self.searched: list[Any] = []
            self.config: dict[str, Any] = {}

        @classmethod
        def from_config(cls, config: dict[str, Any]) -> _FakeMemory:
            instance = cls()
            instance.config = config
            return instance

        def add(
            self,
            messages: list[dict[str, Any]] | None = None,
            *,
            user_id: str,
            **_: Any,
        ) -> dict[str, Any]:
            self.added.append((messages, user_id))
            content = messages[0]["content"] if messages else ""
            return {"results": [{"id": "mem0-1", "memory": content}]}

        def search(
            self, *, query: str, user_id: str, limit: int
        ) -> dict[str, Any]:
            self.searched.append((query, user_id, limit))
            return {"results": [{"id": "mem0-1", "memory": "stored fact", "score": 0.9}]}

    fake_mem0 = ModuleType("mem0")
    fake_mem0.Memory = _FakeMemory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mem0", fake_mem0)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    engine = build_engine("mem0")
    assert isinstance(engine, Mem0Adapter)
    remembered = engine.remember("Alice likes tea", "alice")
    assert remembered.id == "mem0-1"
    results = engine.recall("tea", "alice", k=3)
    assert [(r.memory.id, r.memory.text, r.score) for r in results] == [
        ("mem0-1", "stored fact", 0.9)
    ]

    # Missing credentials remain explicit even with the package importable.
    _clear_credential_env(monkeypatch)
    monkeypatch.setitem(sys.modules, "mem0", fake_mem0)
    with pytest.raises(EngineUnavailableError) as exc_info:
        build_engine("mem0")
    message = str(exc_info.value)
    assert "mem0ai==2.2.1" in message
    assert "OPENAI_API_KEY" in message
    assert "pip install mem0ai==2.2.1" in message
    assert "python -m bench.eval.engines status" in message
    assert exc_info.value.install_command and "mem0ai==2.2.1" in exc_info.value.install_command

    # Missing package error contains exact pinned install instructions.
    monkeypatch.setitem(sys.modules, "mem0", None)
    with pytest.raises(EngineUnavailableError) as exc_info:
        build_engine("mem0")
    message = str(exc_info.value)
    assert "not installed" in message
    assert "mem0ai==2.2.1" in message
    assert "pip install mem0ai==2.2.1" in message

    # Mismatched installed version is rejected against the exact pin.
    monkeypatch.setitem(sys.modules, "mem0", fake_mem0)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(
        registry_module,
        "_distribution_version",
        lambda package: "0.0.1" if package == "mem0ai" else None,
    )
    with pytest.raises(EngineUnavailableError) as exc_info:
        build_engine("mem0")
    assert "does not match pinned version mem0ai==2.2.1" in str(exc_info.value)


def test_zep_wrapper_remains_buildable_and_reports_explicit_errors(monkeypatch):
    _clear_credential_env(monkeypatch)
    monkeypatch.setattr(registry_module, "_distribution_version", lambda package: None)

    class _Message:
        def __init__(self) -> None:
            self.uuid = "zep-msg-1"
            self.content = "Alice likes tea"

    class _UserClient:
        def add(self, *, user_id: str) -> None:
            pass

    class _SearchResult:
        def __init__(self) -> None:
            self.message = _Message()
            self.score = 0.8

    class _MemoryClient:
        def add_session(self, *, session_id: str, user_id: str) -> None:
            pass

        def add(self, *, session_id: str, messages: list[dict[str, Any]]) -> _Message:
            return _Message()

        def search_sessions(self, *, user_id: str, text: str, limit: int) -> Any:
            return SimpleNamespace(results=[_SearchResult()])

    class _FakeZep:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key
            self.user = _UserClient()
            self.memory = _MemoryClient()

    fake_pkg = ModuleType("zep_cloud")
    fake_client_module = ModuleType("zep_cloud.client")
    fake_client_module.Zep = _FakeZep  # type: ignore[attr-defined]
    fake_pkg.client = fake_client_module  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "zep_cloud", fake_pkg)
    monkeypatch.setitem(sys.modules, "zep_cloud.client", fake_client_module)
    monkeypatch.setenv("ZEP_API_KEY", "test-key")
    monkeypatch.setenv("ZEP_INDEX_DELAY_S", "0")

    engine = build_engine("zep")
    assert isinstance(engine, ZepAdapter)
    remembered = engine.remember("Alice likes tea", "alice")
    assert remembered.id == "zep-msg-1"
    results = engine.recall("tea", "alice", k=3)
    assert [(r.memory.id, r.memory.text, r.score) for r in results] == [
        ("zep-msg-1", "Alice likes tea", 0.8)
    ]

    monkeypatch.delenv("ZEP_API_KEY")
    with pytest.raises(EngineUnavailableError) as exc_info:
        build_engine("zep")
    message = str(exc_info.value)
    assert "ZEP_API_KEY" in message
    assert "zep-cloud==4.2.0" in message
    assert "python -m bench.eval.engines status" in message

    monkeypatch.setitem(sys.modules, "zep_cloud", None)
    monkeypatch.setitem(sys.modules, "zep_cloud.client", None)
    with pytest.raises(EngineUnavailableError) as exc_info:
        build_engine("zep")
    assert "zep-cloud==4.2.0" in str(exc_info.value)
    assert "not installed" in str(exc_info.value)


def test_langgraph_wrapper_remains_buildable_and_reports_explicit_errors(monkeypatch):
    _clear_credential_env(monkeypatch)
    monkeypatch.setattr(registry_module, "_distribution_version", lambda package: None)

    class _FakeStore:
        def __init__(self, index: dict[str, Any]) -> None:
            self.index = index
            self.rows: dict[tuple[str, ...], dict[str, dict[str, str]]] = {}

        def put(self, namespace: tuple[str, ...], key: str, value: dict[str, str]) -> None:
            self.rows.setdefault(namespace, {})[key] = value

        def search(
            self, namespace: tuple[str, ...], *, query: str, limit: int
        ) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(key=key, value=value, score=0.75)
                for key, value in list(self.rows.get(namespace, {}).items())[:limit]
            ]

    class _FakeSentenceTransformer:
        def __init__(self, model_path: str, device: str = "cpu") -> None:
            self.model_path = model_path
            self.device = device

        def encode(
            self, texts: Any, *, normalize_embeddings: bool = False, **_: Any
        ) -> Any:
            values = texts if isinstance(texts, list) else [texts]
            return SimpleNamespace(tolist=lambda: [[0.1, 0.2, 0.3, 0.4] for _ in values])

    langgraph_mod = ModuleType("langgraph")
    store_mod = ModuleType("langgraph.store")
    memory_mod = ModuleType("langgraph.store.memory")
    memory_mod.InMemoryStore = _FakeStore  # type: ignore[attr-defined]
    store_mod.memory = memory_mod  # type: ignore[attr-defined]
    langgraph_mod.store = store_mod  # type: ignore[attr-defined]
    st_mod = ModuleType("sentence_transformers")
    st_mod.SentenceTransformer = _FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langgraph", langgraph_mod)
    monkeypatch.setitem(sys.modules, "langgraph.store", store_mod)
    monkeypatch.setitem(sys.modules, "langgraph.store.memory", memory_mod)
    monkeypatch.setitem(sys.modules, "sentence_transformers", st_mod)

    engine = build_engine("langgraph")
    remembered = engine.remember("alpha fact", "alice", "s1")
    results = engine.recall("alpha", "alice", k=5)
    assert remembered.id == results[0].memory.id
    assert results[0].memory.text == "alpha fact"
    assert engine.engine_metadata["fairness_track"] == "B_native_memory_engine"

    # Direct builder also accepts an explicit embedder without sentence-transformers.
    direct = build_langgraph(embedder=lambda texts: [[0.1, 0.2, 0.3, 0.4] for _ in texts])
    assert direct.remember("beta", "bob").text == "beta"

    # Missing encoder dependency is explicit and names the pinned install.
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(EngineUnavailableError) as exc_info:
        build_engine("langgraph")
    assert "sentence-transformers==5.7.0" in str(exc_info.value)
    assert "langgraph-checkpoint==4.4.2" in str(exc_info.value)

    # Missing langgraph package is explicit (clear parent and nested modules).
    monkeypatch.setitem(sys.modules, "langgraph", None)
    monkeypatch.setitem(sys.modules, "langgraph.store", None)
    monkeypatch.setitem(sys.modules, "langgraph.store.memory", None)
    with pytest.raises(EngineUnavailableError) as exc_info:
        build_engine("langgraph")
    message = str(exc_info.value)
    assert "langgraph-checkpoint==4.4.2" in message
    assert "not installed" in message


def test_hippocampai_builders_and_optimized_config(monkeypatch):
    monkeypatch.setattr(registry_module, "_distribution_version", lambda package: None)
    captured: dict[str, Any] = {}

    class _FakeConfig:
        def __init__(self, **kwargs: Any) -> None:
            captured["config_kwargs"] = kwargs

    class _FakeMemoryClient:
        def __init__(self, *, config: Any, **kwargs: Any) -> None:
            captured["client_kwargs"] = kwargs
            captured["config"] = config

    fake_hippo = ModuleType("hippocampai")
    fake_hippo.MemoryClient = _FakeMemoryClient  # type: ignore[attr-defined]
    fake_config_mod = ModuleType("hippocampai.config")
    fake_config_mod.Config = _FakeConfig  # type: ignore[attr-defined]
    fake_hippo.config = fake_config_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hippocampai", fake_hippo)
    monkeypatch.setitem(sys.modules, "hippocampai.config", fake_config_mod)

    default_client = build_hippocampai()
    assert isinstance(default_client, _FakeMemoryClient)
    assert captured["config_kwargs"] == {"_env_file": None}
    assert captured["client_kwargs"] == {"llm_provider": "none", "allow_cloud": False}

    optimized_client = build_hippocampai_optimized()
    assert isinstance(optimized_client, _FakeMemoryClient)
    config_kwargs = captured["config_kwargs"]
    assert config_kwargs["llm_provider"] == "none"
    assert config_kwargs["allow_cloud"] is False
    assert config_kwargs["hnsw_m"] == 64
    assert config_kwargs["ef_construction"] == 512
    assert config_kwargs["ef_search"] == 256
    assert config_kwargs["top_k_qdrant"] == 500
    assert config_kwargs["top_k_final"] == 50
    assert config_kwargs["weight_sim"] == 0.50
    assert config_kwargs["weight_rerank"] == 0.30
    assert config_kwargs["weight_recency"] == 0.10
    assert config_kwargs["weight_importance"] == 0.10
    assert captured["client_kwargs"] == {"llm_provider": "none", "allow_cloud": False}

    monkeypatch.setitem(sys.modules, "hippocampai", None)
    with pytest.raises(EngineUnavailableError) as exc_info:
        build_hippocampai()
    message = str(exc_info.value)
    assert "hippocampai" in message
    assert "python -m bench.eval.engines status" in message


def test_blocked_adapters_raise_exact_errors_and_never_return_fake_results(monkeypatch):
    _clear_credential_env(monkeypatch)
    availability = engine_availability()
    assert MemOS is MemOSAdapter
    assert SuperMemoryAdapter is SupermemoryAdapter

    for engine_name, adapter_cls in BLOCKED_UNVERIFIED.items():
        info = availability[engine_name]
        with pytest.raises(EngineUnavailableError) as build_exc:
            build_engine(engine_name)
        error = build_exc.value
        message = str(error)
        assert error.engine == engine_name
        assert "BLOCKED" in message
        assert info["install_command"] in message
        assert "python -m bench.eval.engines status" in message
        assert "Reproduction instructions:" in message
        assert "No mock memories, synthetic scores, or substituted competitor results" in message
        assert error.install_command == info["install_command"]
        assert error.required_env == info["required_env"]
        if info["pin"]:
            assert info["pin"] in message
        else:
            assert "pin_status=unverified" in message
            assert "pin_unverified" in error.reason
        for env_name in info["required_env"]:
            assert env_name in message

        with pytest.raises(EngineUnavailableError) as ctor_exc:
            adapter_cls()
        assert ctor_exc.value.engine == engine_name

        # Defensive no-fake-path check if construction is bypassed.
        bypass = object.__new__(adapter_cls)
        with pytest.raises(EngineUnavailableError):
            bypass.remember("text", "user")
        with pytest.raises(EngineUnavailableError):
            bypass.recall("query", "user")


def test_pins_match_workflow_and_unverified_packages_are_not_guessed():
    workflow_text = (ROOT / ".github/workflows/memory-comparison.yml").read_text(
        encoding="utf-8"
    )
    expected_workflow_pins = {
        "mem0": "mem0ai==2.2.1",
        "zep": "zep-cloud==4.2.0",
        "langgraph": "langgraph-checkpoint==4.4.2",
        "graphiti": "graphiti-core==1.0.1",
    }
    for engine_name, pin in expected_workflow_pins.items():
        assert ENGINE_PINS[engine_name] == pin
        assert pin in workflow_text, f"workflow pin drift for {engine_name}"
        spec = ENGINE_SPECS[engine_name]
        assert spec["pin"] == pin
        assert spec["pin_status"] == "verified"
        assert pin in (spec["install_command"] or "")
        info = engine_availability()[engine_name]
        assert info["pin"] == pin
        assert info["pin_verified"] is True
        assert info["install_command"]
        assert pin in info["install_command"]

    assert PACKAGE_PINS["mem0ai"] == "2.2.1"
    assert PACKAGE_PINS["zep-cloud"] == "4.2.0"
    assert PACKAGE_PINS["langgraph-checkpoint"] == "4.4.2"
    assert PACKAGE_PINS["graphiti-core"] == "1.0.1"

    unverified_packages = {
        "letta": "letta",
        "memos": "MemoryOS",
        "cognee": "cognee",
        "supermemory": "supermemory",
    }
    for engine_name, package in unverified_packages.items():
        assert ENGINE_PINS[engine_name] is None
        spec = ENGINE_SPECS[engine_name]
        assert spec["package"] == package
        assert spec["pin"] is None
        assert spec["pin_status"] == "unverified"
        assert spec["adapter_status"] == "blocked_unverified"
        assert spec["adapter_verified"] is False
        assert "pip install" in (spec["install_command"] or "")
        assert package in (spec["install_command"] or "")
        # No unsupported exact version is guessed (e.g. package==1.2.3).
        assert f"{package}==" not in (spec["install_command"] or "")
        assert f"{package}==" not in (spec["notes"] or "")

    # MemOS must point at MemoryOS, not the unrelated PyPI 'memos' package.
    assert "unrelated" in (ENGINE_SPECS["memos"]["install_command"] or "")
    assert "MemoryOS" in (ENGINE_SPECS["memos"]["install_command"] or "")


def test_cli_status_and_protocol_emit_machine_readable_json():
    status_proc = subprocess.run(
        [sys.executable, "-m", "bench.eval.engines", "status"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert status_proc.returncode == 0, status_proc.stderr
    status_payload = json.loads(status_proc.stdout)
    assert isinstance(status_payload, dict)
    assert REQUIRED_ENGINES <= set(status_payload)
    for name, info in status_payload.items():
        assert isinstance(info["available"], bool), name
        assert info["status"] in {"AVAILABLE", "BLOCKED"}, name
        assert info["status"] == ("AVAILABLE" if info["available"] else "BLOCKED"), name
        if not info["available"]:
            assert info["blocked_reason"], name
        else:
            assert info["blocked_reason"] is None, name
        if info["package_installed"] is False:
            assert info["available"] is False, name
        assert "verified" in info
        assert "pin" in info
        assert "install_command" in info
        assert "required_env" in info
    # Unverified adapters are blocked regardless of whether packages exist.
    for name in ("graphiti", "letta", "memos", "cognee", "supermemory"):
        assert status_payload[name]["available"] is False
        assert status_payload[name]["status"] == "BLOCKED"
        assert status_payload[name]["package_installed"] is False or (
            status_payload[name]["adapter_status"] == "blocked_unverified"
        )

    protocol_proc = subprocess.run(
        [sys.executable, "-m", "bench.eval.engines", "protocol"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert protocol_proc.returncode == 0, protocol_proc.stderr
    protocol_payload = json.loads(protocol_proc.stdout)
    assert protocol_payload["claims"]["real_competitor_scores_claimed_locally"] is False
    assert set(protocol_payload["tracks"]) == {
        "A_controlled_retrieval",
        "B_native_memory_engine",
    }
    assert REQUIRED_ENGINES <= set(protocol_payload["availability"])


def test_unrelated_control_baseline_still_builds_with_metadata():
    engine = build_engine("bm25_sparse")
    assert isinstance(engine, BM25SparseAdapter)
    assert engine.engine_metadata["fairness_track"] == "A_controlled_retrieval"
    assert engine.engine_metadata["controlled_records"] is True
    assert engine.engine_metadata["expected_index_delay_s"] == 0.0
